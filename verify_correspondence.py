import os
import pandas as pd
import re


def verify_strict_correspondence(image_dir, csv_path, name_col):
    # ================= 1. 读取 CSV =================
    print(f"正在读取 CSV 文件: {csv_path} ...")
    try:
        # 读取 CSV，强制将 Global_ID 转为字符串处理，避免数字/文本格式不一致
        df = pd.read_csv(csv_path, dtype={'Global_ID': str})
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return

    # 检查列是否存在
    if 'Global_ID' not in df.columns:
        print("❌ CSV 中缺少 'Global_ID' 列！")
        return
    if name_col not in df.columns:
        print(f"❌ CSV 中找不到列名: '{name_col}'")
        print(f"CSV 现有的列: {list(df.columns)}")
        print("请在脚本末尾修改 'csv_name_column' 变量。")
        return

    # 构建字典 {ID: Name}
    # key 使用 int 类型，value 使用 strip() 去除首尾空格
    csv_data = {}
    for _, row in df.iterrows():
        gid_str = str(row['Global_ID']).strip()
        name_str = str(row[name_col]).strip()
        if gid_str.isdigit():
            csv_data[int(gid_str)] = name_str

    print(f"CSV 加载完毕，共 {len(csv_data)} 条数据。")
    print("-" * 30)

    # ================= 2. 扫描图片并比对 =================
    print(f"正在扫描图片文件夹: {image_dir} ...")

    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tif', '.bmp'))]

    # 统计数据
    stats = {
        'total_images': len(image_files),
        'matched_ids': set(),
        'mismatched_ids': set(),
        'missing_id_in_csv': set()
    }

    # 错误日志列表
    error_log = []

    for img_file in image_files:
        # 解析文件名
        # 目标：从 "10. 盆_1.jpg" 中提取 ID=10, Name="盆"
        # 正则解释：
        # ^(\d+)      : 开头数字 (ID)
        # \.\s* : 点 + 可选空格
        # (.*?)       : 核心名称 (Group 2)
        # (?:_\d+)?   : 可选后缀 (如 _1, _2)，不放入 Group 2
        # \.[a-zA-Z]+ : 扩展名
        match = re.match(r'^(\d+)\.\s*(.*?)(?:_\d+)?\.[a-zA-Z]+$', img_file)

        if match:
            img_id = int(match.group(1))
            img_name_clean = match.group(2).strip()

            # 情况 A: CSV 里没有这个 ID
            if img_id not in csv_data:
                if img_id not in stats['missing_id_in_csv']:
                    error_log.append({
                        'ID': img_id,
                        'Type': 'ID缺失',
                        'Image_File': img_file,
                        'Image_Name': img_name_clean,
                        'CSV_Name': 'N/A'
                    })
                    stats['missing_id_in_csv'].add(img_id)
                continue

            # 情况 B: 有 ID，开始比对名称
            csv_name = csv_data[img_id]

            # === 严格比对 ===
            if img_name_clean == csv_name:
                stats['matched_ids'].add(img_id)
            else:
                # 记录错误 (去重，防止同ID多张图刷屏)
                if img_id not in stats['mismatched_ids']:
                    error_log.append({
                        'ID': img_id,
                        'Type': '名称不符',
                        'Image_File': img_file,
                        'Image_Name': img_name_clean,
                        'CSV_Name': csv_name
                    })
                    stats['mismatched_ids'].add(img_id)

    # ================= 3. 输出报告 =================
    print("\n" + "=" * 20 + " 严格验证报告 " + "=" * 20)
    print(f"处理图片总数: {stats['total_images']}")
    print(f"✅ 完全匹配 ID 数: {len(stats['matched_ids'])}")
    print(f"❌ 名称不符 ID 数: {len(stats['mismatched_ids'])}")
    print(f"⚠️  CSV缺失 ID 数: {len(stats['missing_id_in_csv'])}")
    print("-" * 50)

    if error_log:
        print("【发现错误 (前 10 条)】:")
        for err in error_log[:10]:
            if err['Type'] == '名称不符':
                print(f"❌ [ID:{err['ID']}] 图片: '{err['Image_Name']}' != CSV: '{err['CSV_Name']}'")
            else:
                print(f"⚠️ [ID:{err['ID']}] CSV中不存在该ID")

        # 保存详细错误报告
        if len(error_log) > 0:
            report_path = os.path.join(os.path.dirname(csv_path), "验证错误报告.csv")
            pd.DataFrame(error_log).to_csv(report_path, index=False, encoding='utf-8-sig')
            print(f"\n📄 完整错误报告已保存至: {report_path}")
            print("请打开该文件查看所有不匹配的项。")
    else:
        print("🎉 完美！在严格匹配模式下，所有图片名称与 CSV 描述完全一致！")


# ================= 配置区域 =================

# 图片文件夹
image_folder = r"F:\考古\pottery_FGVC\中国彩陶总"

# CSV 文件路径
csv_file = r"F:\考古\pottery_FGVC\中国彩陶总csv\中国彩陶总信息.csv"

# 【关键】CSV 里存放器物名称的列名 (请确认你的 CSV 表头)
# 可能是 "器名", "名称", "Title", "Name" 等
csv_name_column = "name"

if __name__ == '__main__':
    verify_strict_correspondence(image_folder, csv_file, csv_name_column)