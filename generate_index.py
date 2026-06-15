import os
import re
import pandas as pd
import json

volume_configs = [
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-安徽江西湖北等卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-安徽江西湖北等卷",
        "vol_name": "中国出土彩陶全集-安徽江西湖北等卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-甘肃卷（上卷）.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-甘肃卷（上卷）",
        "vol_name": "中国出土彩陶全集-甘肃卷（上卷）"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-甘肃卷（下卷）.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-甘肃卷（下卷）",
        "vol_name": "中国出土彩陶全集-甘肃卷（下卷）"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-河北内蒙古辽宁卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-河北内蒙古辽宁卷",
        "vol_name": "中国出土彩陶全集-河北内蒙古辽宁卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-河南卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-河南卷",
        "vol_name": "中国出土彩陶全集-河南卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-青海卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-青海卷",
        "vol_name": "中国出土彩陶全集-青海卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-山西宁夏卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-山西宁夏卷",
        "vol_name": "中国出土彩陶全集-山西宁夏卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-陕西卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-陕西卷",
        "vol_name": "中国出土彩陶全集-陕西卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-上海江苏浙江等卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-上海江苏浙江等卷",
        "vol_name": "中国出土彩陶全集-上海江苏浙江等卷"
    },
    {
        "csv_path": r"F:\考古\pottery_FGVC\提取结果_csv\中国出土彩陶全集-新疆卷.xlsx",
        "img_dir": r"F:\考古\pottery_FGVC\提取结果_pic\中国出土彩陶全集-新疆卷",
        "vol_name": "中国出土彩陶全集-新疆卷"
    },

]

def generate_dataset_index(configs):

    dataset = []
    missing_images = []
    csv_without_images = []
    img_without_csv = []

    total_images = 0

    for config in configs:

        print(f"\n正在处理: {config['vol_name']}")

        df = pd.read_excel(config['csv_path'])

        img_map = {}

        # 扫描图片
        for img_name in os.listdir(config['img_dir']):

            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            match = re.match(r'^(\d+)', img_name)

            if match:

                item_id = int(match.group(1))

                img_path = os.path.join(config['img_dir'], img_name)

                if item_id not in img_map:
                    img_map[item_id] = []

                img_map[item_id].append(img_path)

        csv_ids = set(df['id'].astype(int).tolist())
        img_ids = set(img_map.keys())

        # CSV有但图片没有
        for cid in csv_ids - img_ids:
            csv_without_images.append(f"{config['vol_name']}_{cid}")

        # 图片有但CSV没有
        for iid in img_ids - csv_ids:
            img_without_csv.append(f"{config['vol_name']}_{iid}")

        for _, row in df.iterrows():

            item_id = int(row['id'])

            if item_id not in img_map:
                continue

            images = img_map[item_id]

            total_images += len(images)

            sample = {
                "uid": f"{config['vol_name']}_{item_id}",
                "images": images,
                "culture": str(row.get('culture', "")),
                "name": str(row.get('name', "")),
                "era": str(row.get('era', "")),
                "dimensions": str(row.get('dimensions', "")),
                "excavation": str(row.get('excavation', "")),
                "description": str(row.get('description', "")),
                "vol": config['vol_name']
            }

            dataset.append(sample)

            # 检测图片是否存在
            for img in images:
                if not os.path.exists(img):
                    missing_images.append(img)

    stats = {
        "pottery_samples": len(dataset),
        "total_images": total_images,
        "missing_images": len(missing_images),
        "csv_without_images": len(csv_without_images),
        "img_without_csv": len(img_without_csv)
    }

    return dataset, stats, missing_images, csv_without_images, img_without_csv


dataset, stats, missing_images, csv_without_images, img_without_csv = generate_dataset_index(volume_configs)


with open("pottery_dataset_index.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=4)

with open("dataset_statistics.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=4)

with open("missing_images.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(missing_images))

with open("csv_without_images.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(csv_without_images))

with open("img_without_csv.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(img_without_csv))


print("\n==========================")
print("数据集构建完成")
print("==========================")
print(f"彩陶样本数: {stats['pottery_samples']}")
print(f"图片总数: {stats['total_images']}")
print(f"缺失图片: {stats['missing_images']}")
print(f"CSV无图片: {stats['csv_without_images']}")
print(f"图片无CSV: {stats['img_without_csv']}")