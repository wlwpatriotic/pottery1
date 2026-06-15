import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import random

class PotteryDataset(Dataset):
    def __init__(self, json_path, transform=None, is_train=True):
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        self.transform = transform
        self.is_train = is_train
        self.data = []

        # 过滤 NaN
        for item in raw_data:
            culture = item.get('culture')
            if culture is None or str(culture).lower() == 'nan':
                continue
            self.data.append(item)

        self.cultures = sorted(list(set([d['culture'] for d in self.data])))
        self.culture_to_idx = {name: i for i, name in enumerate(self.cultures)}

        status = "训练模式" if is_train else "验证/测试模式"
        print(f"[{status}] 样本数: {len(self.data)} | 类别数: {len(self.cultures)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 核心逻辑：训练时多视图增强，验证时固定看主图
        if self.is_train:
            img_path = random.choice(item['images'])
        else:
            img_path = item['images'][0]

        # 路径替换逻辑
        windows_base = "F:\\考古\\pottery_FGVC\\提取结果_pic\\"
        linux_base = "/workspace/pottery/提取结果_pic/" 
        img_path = img_path.replace(windows_base, linux_base).replace("\\", "/")

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        label = self.culture_to_idx[item['culture']]
        description = item.get('description')
        if description is None or str(description).lower() == 'nan':
            description = "暂无描述"

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "text": description,
            "uid": item['uid']
        }