import pdfplumber
import re
import pandas as pd
import json
import os
import time
from openai import OpenAI

# ================= 配置区域 =================
# 您的配置
API_KEY = "sk-cxm2BkSaic70wpGSOs4ZrJ8jKooKb5Vcigqyy6747AyQfFHz"
BASE_URL = "https://api.openai-proxy.org/v1"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
MODEL_NAME = "deepseek-chat"

# 文件夹配置
INPUT_FOLDER = "彩陶"  # 你的PDF文件夹
OUTPUT_FOLDER = "提取结果_csv"  # 结果输出文件夹

# 自动创建输出文件夹
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)


# ================= 核心 1：PDF 块提取逻辑 (已修复非1起始问题) =================
def extract_real_content_blocks(pdf_path):
    print(f"正在扫描: {os.path.basename(pdf_path)}")

    # 正则：匹配 "数字. 标题" 或 "数字．标题"
    ITEM_START = re.compile(r'^(\d+)\s*[.．]\s*(\S.*)$')

    # 目录过滤：匹配连续的省略号或点
    TOC_PATTERN = re.compile(r'\.{3,}|…{3,}')

    # 噪点过滤：页码、页眉等
    NOISE = re.compile(r'^\s*---?\s*PAGE\s*\d+\s*---?|^\s*\d+\s*$', re.IGNORECASE)

    raw_blocks = []
    current_block = []
    found_real_start = False

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            # 每50页打印一次进度，避免焦虑
            if (i + 1) % 50 == 0:
                print(f"  ...扫描进度: {i + 1}/{total_pages} 页")

            text = page.extract_text()
            if not text: continue

            lines = text.split('\n')
            for line in lines:
                line = line.strip()

                # 1. 基础过滤：空行、纯页码、目录省略号行、书名页眉
                if not line or NOISE.match(line) or TOC_PATTERN.search(line) or "中国出土" in line:
                    continue

                match = ITEM_START.match(line)

                # 2. 寻找起点 (逻辑已修改：不再强制要求从1开始)
                if not found_real_start:
                    if match:
                        # 获取标题内容，判断长度
                        # 如果是 "301. 旋纹瓶" (短)，认为是起点
                        # 如果是 "1. 考古工作的主要..." (长，可能是前言里的列表)，则忽略
                        if len(line) < 50:
                            found_real_start = True
                            print(f"  ✅ 找到正文起点: '{line}'")
                        else:
                            continue
                    else:
                        continue

                # 3. 块收集逻辑
                if match:
                    # 遇到新编号，保存上一个块，开始新块
                    if current_block:
                        raw_blocks.append(current_block)
                    current_block = [line]
                else:
                    # 是描述内容，追加到当前块
                    if current_block:
                        current_block.append(line)

        # 循环结束，保存最后一个块
        if current_block:
            raw_blocks.append(current_block)

    return raw_blocks


# ================= 核心 2：LLM 语义提取（含重试与降速） =================
def analyze_with_llm(block_lines):
    raw_text = "\n".join(block_lines)
    prompt = f"""
    请整理以下考古文物OCR文本，修复断行并提取为JSON。
    不要提取目录或页眉，只提取文物详情。

    字段：
    - "id": 编号
    - "name": 器名
    - "era": 时代 (如：新石器时代、商周、汉代等)
    - "culture": 文化类型 (如：仰韶文化、马家窑文化、龙山文化等)
    - "dimensions": 尺寸 (数字+单位)
    - "excavation": 出土信息 (修复断行)
    - "description": 描述 (合并多行)

    文本：
    \"\"\"
    {raw_text}
    \"\"\"
    仅返回JSON字符串。
    """

    # 重试机制：最多试3次
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # 💡 关键：每次请求强制暂停 1.5 秒，防止API报错
            time.sleep(1.5)

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
                timeout=40  # 设置超时时间
            )
            content = response.choices[0].message.content
            return json.loads(content)

        except Exception as e:
            print(f"  ⚠️ 网络/API微扰 (第 {attempt + 1} 次重试): {e}")
            if attempt < max_retries - 1:
                time.sleep(3)  # 失败后多休息一会
            else:
                print(f"  ❌ 放弃此条数据")
                return None


# ================= 核心 3：单文件处理逻辑（含防崩溃修复） =================
def process_single_pdf(pdf_path, output_excel_path):
    blocks = extract_real_content_blocks(pdf_path)

    if not blocks:
        print(f"  ⚠️ 警告：在该文件中未找到有效正文（未匹配到 '数字. 标题' 格式）。")
        return

    extracted_data = []
    print(f"  准备处理 {len(blocks)} 条数据...")

    for i, block in enumerate(blocks):
        if (i + 1) % 5 == 0:
            print(f"    Processing [{i + 1}/{len(blocks)}]...")

        result = analyze_with_llm(block)

        if result:
            # 💡 关键修复：防止 TypeError: list indices must be integers
            # 有时候 AI 会返回列表 [{}], 我们强制取第一个元素
            if isinstance(result, list):
                if len(result) > 0:
                    result = result[0]
                else:
                    continue  # 空列表跳过

            # 确保现在是字典再赋值
            if isinstance(result, dict):
                result['raw_text'] = "\n".join(block)
                extracted_data.append(result)

        # 💡 关键功能：每 10 条自动保存一次（防止报错白跑）
        if (i + 1) % 10 == 0 and extracted_data:
            try:
                pd.DataFrame(extracted_data).to_excel(output_excel_path, index=False)
            except Exception as e:
                pass  # 忽略保存时的瞬时文件占用错误

    # 最后保存一次
    if extracted_data:
        pd.DataFrame(extracted_data).to_excel(output_excel_path, index=False)
        print(f"\n  🎉 处理完成！结果已保存至:\n  -> {output_excel_path}")
    else:
        print("  ⚠️ 处理完成，但未提取到有效数据。")


# ================= 主界面：交互式选择 =================
def main():
    # 1. 检查文件夹
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ 错误：找不到文件夹 '{INPUT_FOLDER}'，请先创建并放入PDF。")
        return

    # 2. 列出可用文件
    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith('.pdf')]
    if not files:
        print(f"❌ '{INPUT_FOLDER}' 文件夹下没有 PDF 文件。")
        return

    print(f"📂 '{INPUT_FOLDER}' 文件夹下发现以下文件：")
    print("-" * 30)
    for f in files:
        print(f" - {f}")
    print("-" * 30)

    # 3. 获取用户输入
    target_name = input("👉 请输入要处理的文件名 (无需 .pdf 后缀): ").strip()

    # 4. 自动补全后缀
    if not target_name.lower().endswith('.pdf'):
        target_filename = target_name + ".pdf"
    else:
        target_filename = target_name

    # 5. 构建路径并检查
    input_path = os.path.join(INPUT_FOLDER, target_filename)

    if not os.path.exists(input_path):
        print(f"\n❌ 找不到文件：'{target_filename}'")
        return

    # 6. 生成输出路径并执行
    output_filename = os.path.splitext(target_filename)[0] + ".xlsx"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)

    print(f"\n🚀 开始定向处理：{target_filename}")
    process_single_pdf(input_path, output_path)


if __name__ == "__main__":
    main()