import fitz  # PyMuPDF
import os
import re
import math

# ================= 配置区域 =================
PDF_PATH = "彩陶/中国出土彩陶全集-甘肃卷（下卷）.pdf"
OUTPUT_FOLDER = "提取结果_pic/中国出土彩陶全集-甘肃卷（下卷）"
START_PAGE = 16

# 【核心修改】最大允许的标题长度 (不含序号)
# 如果名字超过这个长度，直接判定为描述，丢弃！
MAX_NAME_LENGTH = 8

# 停用词：遇到这些词必须切断
STOP_WORDS = ["泥质", "夹砂", "红陶", "灰陶", "白陶", "高", "残高", "口径", "底径", "腹径", "出土", "新石器", "大溪", "屈家岭", "年", "～", "—", "（",
              "("]
# ===========================================

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)


def sanitize_filename(name):
    name = name.replace('\n', '').strip()
    name = re.sub(r'[\\/:*?"<>|]', '', name)
    return name


def is_font_bold(span):
    """判断是否加粗"""
    if span["flags"] & 16: return True
    font_name = span["font"].lower()
    if "bold" in font_name or "black" in font_name or "hei" in font_name:
        return True
    return False


def get_page_content(page, last_seq_num=0):
    """
    提取页面中的图片和标题
    """
    # 1. 提取图片 (保持不变)
    img_info_list = page.get_image_info(xrefs=True)
    images = []
    page_area = page.rect.width * page.rect.height

    for img in img_info_list:
        r = fitz.Rect(img['bbox'])
        if r.width < 50 or r.height < 50: continue
        if r.get_area() > page_area * 0.95: continue
        images.append(r)

    # 图片去重/合并
    images.sort(key=lambda x: x.y0)
    final_images = []
    while images:
        curr = images.pop(0)
        i = 0
        while i < len(images):
            other = images[i]
            if (curr & other).get_area() / min(curr.get_area(), other.get_area()) > 0.8:
                curr = curr | other
                images.pop(i)
            else:
                i += 1
        final_images.append(curr)

    # 2. 提取标题 (严格字数限制版)
    captions = []
    text_dict = page.get_text("dict")

    # 正则：匹配 "数字. 名字"
    # 这里的 ([^\s]+) 会匹配到第一个空格为止
    pattern = re.compile(r"^\s*(\d+)\s*[.．\s]\s*([^\s]+)")

    for block in text_dict.get("blocks", []):
        if "lines" not in block: continue
        for line in block["lines"]:
            spans = line["spans"]
            # 这一行的完整文字
            full_text = "".join([s["text"] for s in spans]).strip()

            # --- 预判：如果这一行太长（超过15个字），连正则都不用跑，肯定是描述段落 ---
            if len(full_text) > 15:
                continue

            match = pattern.match(full_text)
            if match:
                seq_str = match.group(1)
                name_str = match.group(2)  # 原始名字

                # --- 过滤器 1: 年份干扰清洗 ---
                seq_num = int(seq_str)
                # 如果序号很大 (19xx)，且包含"年"或"~"，丢弃
                if seq_num > 1900 and ("年" in full_text or "～" in full_text or "-" in full_text):
                    continue
                # 如果序号突增 (例如从 5 跳到 1990)，丢弃
                if last_seq_num > 0 and (seq_num - last_seq_num > 500):
                    continue

                # --- 过滤器 2: 停用词截断 ---
                # 比如 "盆（泥质...）"，遇到括号或泥质直接切
                for sw in STOP_WORDS:
                    if sw in name_str:
                        name_str = name_str.split(sw)[0]

                name_str = name_str.strip()

                # --- 【核心改进】过滤器 3: 字数熔断 ---
                # 名字如果为空，或者超过 8 个字，视为提取错误（把描述当名字了）
                if len(name_str) == 0 or len(name_str) > MAX_NAME_LENGTH:
                    continue

                # --- 过滤器 4: 纯数字或无意义字符 ---
                # 防止把 "4. 5" 这种尺寸数据当成标题
                if name_str.isdigit():
                    continue

                # 记录合格标题
                captions.append({
                    "text": f"{seq_str}. {name_str}",
                    "seq": seq_num,
                    "cx": (line["bbox"][0] + line["bbox"][2]) / 2,
                    "cy": (line["bbox"][1] + line["bbox"][3]) / 2
                })

    return final_images, captions


# ================= 主程序 =================
doc = fitz.open(PDF_PATH)
print(f"=== 开始传统提取 (严格字数限制: {MAX_NAME_LENGTH}字) ===")

# 全局记忆
global_last_title = None
global_last_seq = 0
count = 0

for page_index in range(START_PAGE - 1, len(doc)):
    page = doc[page_index]

    images, captions = get_page_content(page, global_last_seq)

    if not images: continue

    print(f"P{page_index + 1}: 图{len(images)} | 标题{len(captions)}")

    mat = fitz.Matrix(3, 3)

    # === A. 纯图页 -> 继承 ===
    if len(captions) == 0:
        if global_last_title:
            print(f"  -> 继承: {global_last_title}")
            for i, img_rect in enumerate(images):
                base_name = f"{global_last_title}_续{i + 1}"
                # 保存逻辑
                save_path = os.path.join(OUTPUT_FOLDER, sanitize_filename(base_name) + ".jpg")
                dup = 1
                while os.path.exists(save_path):
                    save_path = os.path.join(OUTPUT_FOLDER, sanitize_filename(base_name) + f"_{dup}.jpg")
                    dup += 1
                try:
                    pix = page.get_pixmap(matrix=mat, clip=img_rect, alpha=False)
                    pix.save(save_path)
                    count += 1
                except:
                    pass
        else:
            print("  -> 无标题且无记忆，未命名")
            for i, img_rect in enumerate(images):
                try:
                    pix = page.get_pixmap(matrix=mat, clip=img_rect, alpha=False)
                    pix.save(os.path.join(OUTPUT_FOLDER, f"P{page_index + 1}_未命名_{i + 1}.jpg"))
                    count += 1
                except:
                    pass

    # === B. 单标题 -> 独占 ===
    elif len(captions) == 1:
        cap = captions[0]
        title = cap["text"]
        global_last_title = title
        global_last_seq = cap["seq"]

        print(f"  -> 单标题: {title}")
        for i, img_rect in enumerate(images):
            suffix = f"_{i + 1}" if len(images) > 1 else ""
            save_name = f"{title}{suffix}"
            try:
                pix = page.get_pixmap(matrix=mat, clip=img_rect, alpha=False)
                pix.save(os.path.join(OUTPUT_FOLDER, sanitize_filename(save_name) + ".jpg"))
                count += 1
            except:
                pass

    # === C. 多标题 -> 距离匹配 ===
    else:
        print(f"  -> 多标题匹配")
        captions.sort(key=lambda x: x["cy"])
        global_last_title = captions[-1]["text"]
        global_last_seq = captions[-1]["seq"]

        for i, img_rect in enumerate(images):
            img_cx = (img_rect.x0 + img_rect.x1) / 2
            img_cy = (img_rect.y0 + img_rect.y1) / 2

            # 找最近
            best_cap = None
            min_dist = float('inf')
            for cap in captions:
                dist = math.sqrt((cap["cx"] - img_cx) ** 2 + (cap["cy"] - img_cy) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    best_cap = cap

            save_name = best_cap["text"]
            try:
                pix = page.get_pixmap(matrix=mat, clip=img_rect, alpha=False)
                save_path = os.path.join(OUTPUT_FOLDER, sanitize_filename(save_name) + ".jpg")
                dup = 1
                while os.path.exists(save_path):
                    save_path = os.path.join(OUTPUT_FOLDER, sanitize_filename(save_name) + f"_{dup}.jpg")
                    dup += 1
                pix.save(save_path)
                count += 1
            except:
                pass

print(f"\n全部完成！共提取 {count} 张。文件夹: {OUTPUT_FOLDER}")