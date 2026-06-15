import os
import pandas as pd


def merge_excel_to_csv(source_dir, output_file):
    # ==========================================
    # 1. 配置顺序 (必须与图片处理时的顺序严格一致)
    # ==========================================
    # 这里的名字是不带 .xlsx 后缀的，脚本会自动添加
    file_order_bases = [
        "中国出土彩陶全集-安徽江西湖北等卷",
        "中国出土彩陶全集-甘肃卷（上卷）",
        "中国出土彩陶全集-甘肃卷（下卷）",
        "中国出土彩陶全集-河北内蒙古辽宁卷",
        "中国出土彩陶全集-河南卷",
        "中国出土彩陶全集-青海卷",
        "中国出土彩陶全集-山西宁夏卷",
        "中国出土彩陶全集-陕西卷",
        "中国出土彩陶全集-上海江苏浙江等卷",
        "中国出土彩陶全集-新疆卷"
    ]

    print(f"开始合并 {len(file_order_bases)} 个表格文件...")

    # 用于存放所有数据的列表
    all_dfs = []

    # 全局计数器 (用于验证行数)
    total_rows = 0

    for base_name in file_order_bases:
        # 拼接完整文件名
        filename = base_name + ".xlsx"
        file_path = os.path.join(source_dir, filename)

        if not os.path.exists(file_path):
            print(f"[警告] 找不到文件: {filename}，已跳过！")
            continue

        print(f"正在读取: {filename} ...", end="")

        try:
            # 读取 Excel 文件
            # engine='openpyxl' 是读取 xlsx 的标准引擎
            df = pd.read_excel(file_path, engine='openpyxl')

            # 获取当前行数
            current_rows = len(df)
            total_rows += current_rows

            # (可选) 如果原来的表格里有“序号”列，建议按原来的序号排一下序，
            # 确保和图片处理时的顺序逻辑一致（图片是按文件名 1,2,3... 排序的）
            # 假设你的第一列或者是名为 "序号"、"No" 的列。
            # 这里如果不确定列名，默认不排序，直接按 Excel 行顺序读取。
            # df = df.sort_values(by='你的序号列名')

            # 添加一列记录来源，方便后续追溯 (可选)
            df['Source_File'] = base_name

            all_dfs.append(df)
            print(f" 成功 (行数: {current_rows})")

        except Exception as e:
            print(f" 读取失败! 错误: {e}")

    print("-" * 30)

    if all_dfs:
        # 2. 合并所有数据
        merged_df = pd.concat(all_dfs, ignore_index=True)

        # 3. 核心步骤：生成新的全局序号
        # 这将生成 1, 2, 3, 4 ... 的序列，对应合并后的图片文件名
        # 假设我们将这个新列放在第一列，命名为 'Global_ID'
        merged_df.insert(0, 'Global_ID', range(1, 1 + len(merged_df)))

        print(f"合并完成！总行数: {len(merged_df)}")
        print(f"正在保存为 CSV: {output_file}")

        # 4. 保存为 CSV
        # encoding='utf-8-sig' 是为了防止 Excel 打开 CSV 出现中文乱码
        merged_df.to_csv(output_file, index=False, encoding='utf-8-sig')

        print("✅ 处理完毕！")
    else:
        print("❌ 没有读取到任何数据，请检查路径。")


# ================= 配置区域 =================

# Excel 文件所在的文件夹路径 (请修改为你存放 xlsx 文件的路径)
source_folder_path = r"F:\考古\pottery_FGVC\提取结果_csv"

# 输出的 CSV 文件路径
output_csv_path = r"F:\考古\pottery_FGVC\中国彩陶总csv\中国彩陶总信息.csv"

if __name__ == '__main__':
    merge_excel_to_csv(source_folder_path, output_csv_path)