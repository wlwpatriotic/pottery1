# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import json
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, Subset
# from torchvision import transforms
# from tqdm import tqdm
# from sklearn.model_selection import train_test_split # 需要 pip install scikit-learn

# from dataset import PotteryMultiTaskDataset
# from model import PotteryMultiTaskModel

# def build_label_dicts(json_path):
#     with open(json_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)
#     cultures, names = set(), set()
#     for item in data:
#         if item.get('culture') and item.get('name'):
#             cultures.add(item['culture'])
#             names.add(item['name'])
#     culture2id = {c: i for i, c in enumerate(sorted(list(cultures)))}
#     name2id = {n: i for i, n in enumerate(sorted(list(names)))}
#     return culture2id, name2id

# def main():
#     JSON_PATH = 'pottery_dataset_index.json'
#     BATCH_SIZE = 16
#     EPOCHS = 20
#     LR = 1e-4
#     DEVICE = "cuda:0"

#     print("📊 正在扫描数据集类别...")
#     culture2id, name2id = build_label_dicts(JSON_PATH)
#     num_cultures = len(culture2id)
#     num_names = len(name2id)
    
#     # --- 1. 定义两种截然不同的处理方式 ---
#     # 训练时：疯狂“折磨”图片，增加鲁棒性
#     train_transform = transforms.Compose([
#         transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
#         transforms.RandomHorizontalFlip(),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])
    
#     # 考试时：端端正正，不加干扰
#     val_transform = transforms.Compose([
#         transforms.Resize(280),
#         transforms.CenterCrop(256),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])

#     print("📦 正在进行 80/20 数据集严格切分...")
#     # 这里有点小技巧：我们建两个 Dataset 实例，一个绑训练特效，一个绑考试特效
#     full_train_dataset = PotteryMultiTaskDataset(JSON_PATH, train_transform, culture2id, name2id)
#     full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
    
#     # 获取所有数据的索引，进行 8:2 随机打乱切分
#     indices = list(range(len(full_train_dataset)))
#     train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42) # random_state保证每次切分一致
    
#     # 组装最终的训练集和验证集
#     train_dataset = Subset(full_train_dataset, train_indices)
#     val_dataset = Subset(full_val_dataset, val_indices)
    
#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
#     val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

#     print(f"✅ 训练集(开卷): {len(train_dataset)} 张 | 验证集(闭卷): {len(val_dataset)} 张")

#     print("🧠 正在初始化 Swin-v2 双头多任务模型...")
#     model = PotteryMultiTaskModel(num_cultures, num_names).to(DEVICE)
    
#     criterion_culture = nn.CrossEntropyLoss()
#     criterion_name = nn.CrossEntropyLoss()
#     optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

#     print("\n🔥 开始真实的联合训练与考试！")
#     for epoch in range(EPOCHS):
#         # ========== 训练阶段 ==========
#         model.train()
#         train_loss = 0
#         loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
#         for images, labels_culture, labels_name in loop:
#             images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
            
#             optimizer.zero_grad()
#             preds_culture, preds_name = model(images)
#             loss = criterion_culture(preds_culture, labels_culture) + criterion_name(preds_name, labels_name)
#             loss.backward()
#             optimizer.step()
#             train_loss += loss.item()
#             loop.set_postfix(loss=loss.item())

#         # ========== 闭卷考试阶段 (验证集) ==========
#         model.eval()
#         val_correct_culture = 0
#         val_correct_name = 0
#         val_total = 0
        
#         # 考试时不计算梯度，省显存
#         with torch.no_grad():
#             for images, labels_culture, labels_name in val_loader:
#                 images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
                
#                 preds_culture, preds_name = model(images)
                
#                 _, predicted_c = torch.max(preds_culture, 1)
#                 _, predicted_n = torch.max(preds_name, 1)
                
#                 val_correct_culture += (predicted_c == labels_culture).sum().item()
#                 val_correct_name += (predicted_n == labels_name).sum().item()
#                 val_total += labels_culture.size(0)

#         acc_culture = 100 * val_correct_culture / val_total
#         acc_name = 100 * val_correct_name / val_total
        
#         print(f"🎯 Epoch {epoch+1} 真实成绩 | 文化准确率: {acc_culture:.2f}% | 器型准确率: {acc_name:.2f}%\n")

#     print("🎉 训练完成！正在保存模型...")
#     torch.save(model.state_dict(), "pottery_multitask_swin_real.pth")

# if __name__ == "__main__":
#     main()



#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________








import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from dataset import PotteryMultiTaskDataset
from model import PotteryMultiTaskModel

# ================= 1. 考古学层级感知损失函数 (保留之前的核心资产) =================
class TaxonomyAwareLoss(nn.Module):
    def __init__(self, taxonomy_json_path, num_classes, sibling_penalty=0.5):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(reduction='none') 
        self.sibling_penalty = sibling_penalty
        
        with open(taxonomy_json_path, 'r', encoding='utf-8') as f:
            tax_data = json.load(f)
        self.mapping = tax_data['mapping']
        
        self.class2super = torch.zeros(num_classes, dtype=torch.long)
        for str_id, info in self.mapping.items():
            self.class2super[int(str_id)] = info['super_id']
            
    def forward(self, logits, targets):
        base_loss = self.ce_loss(logits, targets)
        _, preds = torch.max(logits, dim=1)
        self.class2super = self.class2super.to(targets.device)
        
        pred_super = self.class2super[preds]
        target_super = self.class2super[targets]
        
        weights = torch.ones_like(targets, dtype=torch.float)
        sibling_mask = (preds != targets) & (pred_super == target_super)
        weights[sibling_mask] = self.sibling_penalty
        
        weighted_loss = base_loss * weights
        return weighted_loss.mean()

# ================= 辅助函数 =================
def build_label_dicts(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    cultures, names = set(), set()
    for item in data:
        if item.get('culture') and item.get('name'):
            cultures.add(item['culture'])
            names.add(item['name'])
    culture2id = {c: i for i, c in enumerate(sorted(list(cultures)))}
    name2id = {n: i for i, n in enumerate(sorted(list(names)))}
    return culture2id, name2id

def main():
    JSON_PATH = 'pottery_dataset_index.json'
    TAXONOMY_PATH = 'culture_taxonomy_fixed.json'
    BATCH_SIZE = 16
    EPOCHS = 20
    LR = 1e-4
    DEVICE = "cuda:0"

    print("📊 正在初始化多模态数据集...")
    culture2id, name2id = build_label_dicts(JSON_PATH)
    num_cultures = len(culture2id)
    num_names = len(name2id)
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(280),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_train_dataset = PotteryMultiTaskDataset(JSON_PATH, train_transform, culture2id, name2id)
    full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
    
    indices = list(range(len(full_train_dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
    
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print("🧠 正在加载含中文 BERT 导师的双分支模型...")
    model = PotteryMultiTaskModel(num_cultures, num_names).to(DEVICE)
    
    # ================= 2. 核心：三大 Loss 函数集结 =================
    # 任务 1：用专家族谱指导的文化分类 Loss
    criterion_culture = TaxonomyAwareLoss(taxonomy_json_path=TAXONOMY_PATH, num_classes=num_cultures, sibling_penalty=0.5)
    # 任务 2：常规器型分类 Loss
    criterion_name = nn.CrossEntropyLoss()
    # 🌟任务 3 (新科技)：跨模态知识蒸馏 Loss (Cosine Similarity)🌟
    criterion_kd = nn.CosineEmbeddingLoss()
    
    # 注意：BERT 老师被冻结了，我们只优化 Swin-v2 学徒的参数！
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)

    print("\n🔥 开始跨模态知识蒸馏训练！(请注意显存占用情况)")
    for epoch in range(EPOCHS):
        # ========== 训练阶段 (边看图边听导师讲解) ==========
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        
        # DataLoader 现在会吐出 5 样东西：图片、标签、标签、文字ID、文字掩码
        for images, labels_culture, labels_name, input_ids, attention_mask in loop:
            images = images.to(DEVICE)
            labels_culture = labels_culture.to(DEVICE)
            labels_name = labels_name.to(DEVICE)
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            
            optimizer.zero_grad()
            
            # 模型全功率输出：预测分类 + 视觉特征 + 导师给的标准文本特征
            preds_culture, preds_name, vis_proj, text_feat = model(images, input_ids, attention_mask)
            
            # 基础大面：分类 Loss
            loss_cls = criterion_culture(preds_culture, labels_culture) + criterion_name(preds_name, labels_name)
            
            # 🌟灵魂注入：知识蒸馏 Loss🌟
            # 目标标志为 1，意思是我们希望视觉特征(vis_proj)和文本特征(text_feat)的方向高度一致(Cosine 夹角为0)
            target_kd = torch.ones(vis_proj.size(0)).to(DEVICE) 
            loss_kd = criterion_kd(vis_proj, text_feat, target_kd)
            
            # 把三个 Loss 按一定比例缝合 (我们可以给蒸馏 Loss 一定的权重，这里暂定 1.0)
            loss = loss_cls + loss_kd
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item(), kd=loss_kd.item())

        # ========== 考试阶段 (收走课本，闭卷纯看图) ==========
        model.eval()
        val_correct_culture = 0
        val_correct_name = 0
        val_total = 0
        
        with torch.no_grad():
            # 考场上，我们刻意不给 input_ids 和 attention_mask！
            for images, labels_culture, labels_name, _, _ in val_loader:
                images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
                
                # 模型自动切换为推理模式，只返回两个分类预测
                preds_culture, preds_name = model(images) 
                
                _, predicted_c = torch.max(preds_culture, 1)
                _, predicted_n = torch.max(preds_name, 1)
                
                val_correct_culture += (predicted_c == labels_culture).sum().item()
                val_correct_name += (predicted_n == labels_name).sum().item()
                val_total += labels_culture.size(0)

        acc_culture = 100 * val_correct_culture / val_total
        acc_name = 100 * val_correct_name / val_total
        
        print(f"🎯 Epoch {epoch+1} (纯视觉闭卷) | 文化准度: {acc_culture:.2f}% | 器型准度: {acc_name:.2f}%\n")

    print("🎉 跨模态大成！正在保存终极模型...")
    torch.save(model.state_dict(), "pottery_multitask_swin_distilled.pth")

if __name__ == "__main__":
    main()