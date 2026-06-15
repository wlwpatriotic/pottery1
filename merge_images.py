import os
import shutil
import re


def sort_key(filename):
    """
    用于文件排序的辅助函数。
    提取文件名开头的数字进行数值排序。
    """
    match = re.match(r'^(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0


def merge_and_rename_images(source_dir, target_dir):
    # 1. 如果目标文件夹不存在，则创建
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"已创建目标文件夹: {target_dir}")
    else:
        print(f"目标文件夹已存在: {target_dir}")

    # 全局计数器，用于生成新的序号
    global_counter = 0

    # 统计数据
    total_files_copied = 0

    # =======================================================
    # 修改点：不再自动读取所有文件夹，而是指定顺序列表
    # 注意：这里的文件夹名称必须与你电脑上的完全一致（包括括号的全角/半角）
    # =======================================================
    folder_order = [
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

    print(f"准备处理 {len(folder_order)} 个指定的子文件夹...")
    print("-" * 30)

    for subfolder in folder_order:
        current_subfolder_path = os.path.join(source_dir, subfolder)

        # 检查文件夹是否存在，防止报错
        if not os.path.exists(current_subfolder_path):
            print(f"[警告] 找不到文件夹: {subfolder}，已跳过")
            continue

        print(f"正在处理: {subfolder}")

        # 获取子文件夹内的所有图片文件
        files = [f for f in os.listdir(current_subfolder_path) if
                 f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif'))]

        # 关键：对文件进行自然排序 (1, 2, ... 10)
        files.sort(key=sort_key)

        # 重置当前文件夹的旧序号记录
        # 设为 -1 确保进入新文件夹后，第一张图一定会被视为新文物（global_counter + 1）
        last_old_index = -1

        for filename in files:
            # 解析文件名
            match = re.match(r'^(\d+)\.\s*(.*)$', filename)

            if match:
                old_index = int(match.group(1))
                rest_of_name = match.group(2)  # 比如 "盆_1.jpg"

                # 逻辑判断：是否为新文物
                if old_index != last_old_index:
                    global_counter += 1
                    last_old_index = old_index

                # 构建新文件名： "全局序号. 原名后缀"
                new_filename = f"{global_counter}. {rest_of_name}"

                # 完整路径
                src_file_path = os.path.join(current_subfolder_path, filename)
                dst_file_path = os.path.join(target_dir, new_filename)

                # 复制文件
                shutil.copy2(src_file_path, dst_file_path)

                # 打印日志（可选：为了运行速度，可以注释掉下面这行print）
                # print(f"复制: [{subfolder}/{filename}] -> [{new_filename}]")
                total_files_copied += 1

    print("-" * 30)
    print(f"处理完成！")
    print(f"共合并图片: {total_files_copied} 张")
    print(f"总计文物数量 (新序号最大值): {global_counter}")


# ================= 配置区域 =================

# 这里是你刚才要求的路径
source_folder = r"F:\考古\pottery_FGVC\提取结果_pic"
target_folder = r"F:\考古\pottery_FGVC\中国彩陶总"

# 执行主函数
if __name__ == '__main__':
    merge_and_rename_images(source_folder, target_folder)