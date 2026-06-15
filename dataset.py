# # dataset.py
# import json
# from PIL import Image
# from torch.utils.data import Dataset

# class PotteryMultiTaskDataset(Dataset):
#     def __init__(self, json_path, transform, culture2id, name2id):
#         # 1. 加载 JSON 数据
#         with open(json_path, 'r', encoding='utf-8') as f:
#             raw_data = json.load(f)
            
#         # 过滤掉没有文化或器型标签的脏数据
#         self.data = [
#             item for item in raw_data 
#             if item.get('culture') and item.get('name')
#         ]
        
#         self.transform = transform
#         self.culture2id = culture2id
#         self.name2id = name2id

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         item = self.data[idx]
        
#         # 🌟 强制只读取第 0 张图（全局主图）
#         primary_image_path = item['images'][0] 
        
#         # 提取双标签并转为数字 ID
#         label_culture = self.culture2id[item['culture']]
#         label_name = self.name2id[item['name']]
        
#         # 加载图片 (转为RGB防报错)
#         image = Image.open(primary_image_path).convert('RGB')
        
#         # 应用数据增强 (缩放、裁剪等)
#         if self.transform:
#             image = self.transform(image)
            
#         return image, label_culture, label_name
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________






import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class PotteryMultiTaskDataset(Dataset):
    def __init__(self, json_path, transform=None, culture2id=None, name2id=None):
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        # 过滤出含有完整标签的器物
        self.data = [
            item for item in raw_data 
            if item.get('culture') and item.get('name')
        ]
        
        self.transform = transform
        self.culture2id = culture2id
        self.name2id = name2id
        
        # 🌟 新增：挂载 Hugging Face 的中文预训练分词器 (Tokenizer)
        # 第一次运行会自动下载几兆的词表文件，之后会缓存
        print("⏳ 正在加载预训练的 Bert Tokenizer...")
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # ================= 1. 视觉模态：图片处理 =================
        img_path = item['images'][0] 
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        # ================= 2. 标签提取 =================
        label_c = self.culture2id[item['culture']]
        label_n = self.name2id[item['name']]
        
        # ================= 3. 🌟 新增文本模态：专家描述处理 🌟 =================
        text = item.get('description', '')
        
        # 将中文文字转化为 BERT 能看懂的 Token ID 矩阵
        encoding = self.tokenizer(
            text,
            padding='max_length',  # 不够长的补齐
            truncation=True,       # 太长的截断
            max_length=128,        # 128 个词对彩陶描述绝对够用了
            return_tensors='pt'    # 返回 PyTorch Tensor
        )
        
        # 剥离多余的维度
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)

        # 现在，Dataset 每次会吐出 5 样东西：图片、文化答案、器型答案、文字密码、文字注意力掩码
        return image, torch.tensor(label_c, dtype=torch.long), torch.tensor(label_n, dtype=torch.long), input_ids, attention_mask

# ================ 简单的自测脚本 ================
if __name__ == "__main__":
    print("🚀 启动数据集多模态测试...")
    # 临时造一个假的字典用于测试
    dummy_c = {"崧泽文化": 0}
    dummy_n = {"罐": 0}
    
    # 初始化数据集
    test_dataset = PotteryMultiTaskDataset('pottery_dataset_index.json', transform=None, culture2id=dummy_c, name2id=dummy_n)
    
    # 抓取第一件物品看看输出
    img, l_c, l_n, input_ids, mask = test_dataset[0]
    
    print("\n✅ 数据集升级成功！")
    print(f"📦 吐出的文字 ID 矩阵形状: {input_ids.shape}")
    print(f"🧩 这些神秘数字还原回来是: {test_dataset.tokenizer.decode(input_ids, skip_special_tokens=True)}")




