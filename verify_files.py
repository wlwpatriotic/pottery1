import os
import re


def verify_images(root_path):
    # 统计数据
    total_image_count = 0
    total_subfolders = 0
    error_folders = []

    # 允许的图片扩展名
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    print(f"开始验证路径: {root_path}")
    print("-" * 50)

    if not os.path.exists(root_path):
        print(f"错误: 找不到路径 {root_path}")
        return

    # 获取所有子文件夹并排序
    subfolders = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    subfolders.sort()

    for subfolder in subfolders:
        total_subfolders += 1
        subfolder_path = os.path.join(root_path, subfolder)

        # 获取图片文件
        files = [f for f in os.listdir(subfolder_path) if f.lower().endswith(valid_extensions)]
        count = len(files)
        total_image_count += count

        # 提取序号列表
        ids = []
        for f in files:
            # 匹配开头的数字
            match = re.match(r'^(\d+)', f)
            if match:
                ids.append(int(match.group(1)))

        # 如果文件夹是空的，跳过
        if not ids:
            print(f"[警告] {subfolder}: 没有找到符合命名规则的图片")
            continue

        # --- 验证逻辑 ---

        # 1. 排序序号
        ids.sort()

        # 2. 去重，查看纯粹的序号序列 (例如 [1, 1, 2, 2, 3] -> [1, 2, 3])
        unique_ids = sorted(list(set(ids)))

        # 检查是否从 1 开始 (视情况而定，通常应该是 1)
        start_msg = ""
        if unique_ids[0] != 1:
            start_msg = f" (起始序号为 {unique_ids[0]})"

        # 检查是否有断号
        # 生成一个理论上应该存在的连续列表：从最小值到最大值
        expected_range = list(range(unique_ids[0], unique_ids[-1] + 1))

        # 找出缺失的序号 (理论列表 - 实际列表)
        missing_ids = sorted(list(set(expected_range) - set(unique_ids)))

        if missing_ids:
            print(f"[❌ 失败] {subfolder}: 发现断号! 缺失序号: {missing_ids}")
            error_folders.append(subfolder)
        else:
            # 只有在非常详细模式下才打印通过的文件夹，避免刷屏，或者简略打印
            # 这里打印简略信息
            print(f"[✅ 通过] {subfolder:<20} | 数量: {count} | 序号范围: {unique_ids[0]}~{unique_ids[-1]}")

    print("-" * 50)
    print("验证汇总报告:")
    print(f"扫描子文件夹数: {total_subfolders}")
    print(f"图片总数量: {total_image_count}")

    if error_folders:
        print(f"\n发现 {len(error_folders)} 个文件夹存在序号不连续问题:")
        for folder in error_folders:
            print(f" - {folder}")
    else:
        print("\n完美！所有文件夹内的序号都是连续递增的（中间无跳号）。")


# ================= 配置 =================
# 注意：路径字符串前加 r 防止转义
target_path = r"F:\考古\pottery_FGVC\提取结果_pic"

if __name__ == '__main__':
    verify_images(target_path)