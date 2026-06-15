import json
import torch
from torch.utils.data import Dataset
from PIL import Image
# 引入 BertTokenizer (因为 CLIP 的文本端也是用它处理词表)
from transformers import BertTokenizer

class PotteryMultiTaskDatasetCLIP(Dataset): # 🌟 修改了类名，加了 CLIP 后缀
    def __init__(self, json_path, transform, culture2id, name2id):
        self.transform = transform
        self.culture2id = culture2id
        self.name2id = name2id
        
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        self.data = [
            item for item in raw_data 
            if item.get('culture') and item.get('name')
        ]
        
        # 🌟 核心修改：让 Tokenizer 直接去读 CLIP 的官方字典，保证 100% 严谨匹配！
        print("⏳ 正在加载 Chinese-CLIP 的专属原生 Tokenizer...")
        self.tokenizer = BertTokenizer.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        img_path = item['images'][0]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        culture_label = self.culture2id[item['culture']]
        name_label = self.name2id[item['name']]
        
        # 提取专家的文本描述
        text_desc = item.get('description', '')
        if not text_desc:
            text_desc = f"这是一件{item['culture']}的{item['name']}。"
            
        # 文本转换为 Token (CLIP 文本塔标准长度通常设为 52 或 77)
        encoding = self.tokenizer(
            text_desc,
            padding='max_length',
            truncation=True,
            max_length=77,  # CLIP 的经典上下文长度是 77
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        return image, culture_label, name_label, input_ids, attention_mask