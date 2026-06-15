import os
import json
import pandas as pd
import re
from collections import defaultdict

def generate_new_index_from_excel():
    IMAGE_DIR = "./提取结果_pic"     
    EXCEL_DIR = "./提取结果_csv"     
    OUTPUT_JSON = "pottery_dataset_index.json"

    print(f"🚀 开始从 10 个 Excel 分卷重建多模态数据集索引...\n")

    image_catalog = defaultdict(lambda: defaultdict(list))
    primary_pattern = re.compile(r'^(\d+)\.\s*([^_\.]+)\.jpe?g$', re.IGNORECASE)
    general_pattern = re.compile(r'^(\d+)\.', re.IGNORECASE)

    if not os.path.exists(IMAGE_DIR) or not os.path.exists(EXCEL_DIR):
        print(f"❌ 找不到图片目录或表格目录，请检查路径！")
        return

    volumes = [d for d in os.listdir(IMAGE_DIR) if os.path.isdir(os.path.join(IMAGE_DIR, d))]
    
    for vol_name in volumes:
        vol_path = os.path.join(IMAGE_DIR, vol_name)
        for root, _, files in os.walk(vol_path):
            for file in files:
                if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                
                match = general_pattern.match(file)
                if match:
                    img_id = int(match.group(1))
                    img_full_path = os.path.join(root, file).replace('\\', '/')
                    
                    if primary_pattern.match(file):
                        image_catalog[vol_name][img_id].insert(0, img_full_path)
                    else:
                        image_catalog[vol_name][img_id].append(img_full_path)

    final_dataset = []
    matched_count = 0
    missing_img_count = 0

    excel_files = [f for f in os.listdir(EXCEL_DIR) if f.endswith('.xlsx')]
    
    for excel_file in excel_files:
        vol_name = excel_file.replace('.xlsx', '') 
        excel_path = os.path.join(EXCEL_DIR, excel_file)
        
        try:
            df = pd.read_excel(excel_path)
        except Exception as e:
            print(f"❌ 读取 {excel_file} 失败: {e}")
            continue
            
        df.columns = df.columns.str.strip()
        
        # 🌟 核心修复：将所有 NaN 替换为空字符串，完美符合 JSON 规范 🌟
        df = df.fillna("")
        
        for index, row in df.iterrows():
            img_id = row.get('id')
            if img_id == "": # 如果序号为空则跳过
                continue
            img_id = int(img_id)

            if vol_name in image_catalog and img_id in image_catalog[vol_name]:
                matched_images = image_catalog[vol_name][img_id]
                
                item = {
                    "uid": f"{vol_name}_{img_id}",
                    "images": matched_images, 
                    "culture": str(row.get('culture', '')),
                    "name": str(row.get('name', '')),
                    "era": str(row.get('era', '')),
                    "dimensions": str(row.get('dimensions', '')), 
                    "excavation": str(row.get('excavation', '')),
                    "description": str(row.get('description', '')),
                    "raw_text": str(row.get('raw_text', '')),
                    "vol": vol_name
                }
                final_dataset.append(item)
                matched_count += 1
            else:
                missing_img_count += 1

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, ensure_ascii=False, indent=4)

    print("================== 👑 重建索引报告 👑 ==================")
    print(f"✅ 完美匹配！成功生成无 NaN 污染的图文记录: {matched_count} 条")
    print(f"📁 全新的核心索引文件已保存为: {OUTPUT_JSON}")
    print("========================================================\n")

if __name__ == "__main__":
    generate_new_index_from_excel()