import os
import json
from PIL import Image
from rembg import remove
from tqdm import tqdm

def main():
    OLD_JSON_PATH = 'pottery_dataset_index.json'
    NEW_JSON_PATH = 'pottery_dataset_index_nobg.json'
    # 最终的大文件夹
    ROOT_OUTPUT_DIR = 'pottery_cleaned_data'

    os.makedirs(ROOT_OUTPUT_DIR, exist_ok=True)

    print("📊 正在解析原始索引文件...")
    with open(OLD_JSON_PATH, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # 过滤出同时具备文化和器型标签的 2454 个样本
    valid_data = [
        item for item in raw_data 
        if item.get('culture') and item.get('name')
    ]
    
    print(f"🎯 识别到有效主视图样本: {len(valid_data)} 个。")
    new_data_list = []

    print("🔪 启动 V2.0 层次化抠图流水线...")
    for item in tqdm(valid_data):
        # 1. 只取 images 列表的第一张图（主视图）
        if not item['images']:
            continue
            
        original_img_path = item['images'][0]
        
        # 2. 从原路径中提取卷名
        # 原路径示例: ./提取结果_pic/中国出土彩陶全集-上海江苏浙江等卷/1. 罐.jpg
        path_parts = original_img_path.split('/')
        if len(path_parts) < 3:
            continue
            
        volume_name = path_parts[2]  # 获取 "中国出土彩陶全集-上海江苏浙江等卷"
        
        # 3. 在新大文件夹下创建对应的子文件夹
        volume_dir = os.path.join(ROOT_OUTPUT_DIR, volume_name)
        os.makedirs(volume_dir, exist_ok=True)

        try:
            # 4. 执行抠图魔法
            input_image = Image.open(original_img_path).convert('RGB')
            output_image = remove(input_image)
            
            # 创建黑底并粘贴
            black_bg = Image.new("RGB", output_image.size, (0, 0, 0))
            black_bg.paste(output_image, mask=output_image.split()[3])
            
            # 5. 构建新的保存路径
            file_name = os.path.basename(original_img_path)
            # 为了防止重名，可以加上 uid 前缀，或者保留原名
            save_path = os.path.join(volume_dir, f"cleansed_{file_name}")
            
            # 保存
            black_bg.save(save_path, format='JPEG', quality=95)
            
            # 6. 构建新的 JSON 条目
            new_item = item.copy()
            # 重点：新的条目中 images 列表只保留这一张抠好的主视图图
            new_item['images'] = [save_path]
            new_data_list.append(new_item)
            
        except Exception as e:
            print(f"\n⚠️ 处理错误 {original_img_path}: {e}")

    # 保存新的索引文件
    with open(NEW_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(new_data_list, f, ensure_ascii=False, indent=4)

    print(f"\n🎉 处理完成！")
    print(f"📂 结构化数据已保存至: {ROOT_OUTPUT_DIR}/ (包含 10 个子文件夹)")
    print(f"📝 新索引文件已生成: {NEW_JSON_PATH}")

if __name__ == "__main__":
    main()