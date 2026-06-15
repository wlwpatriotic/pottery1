import os
# 严格绑定 0 号显卡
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

# =====================================================================
# 🌟 核心创新点：考古学层级感知损失函数 (Taxonomy-Aware Loss) 🌟
# =====================================================================
class TaxonomyAwareLoss(nn.Module):
    def __init__(self, taxonomy_json_path, num_classes, sibling_penalty=0.5):
        super().__init__()
        # reduction='none' 意味着先不求平均，方便我们给每个样本单独乘权重
        self.ce_loss = nn.CrossEntropyLoss(reduction='none') 
        self.sibling_penalty = sibling_penalty
        
        # 1. 加载整理好的族谱 JSON
        with open(taxonomy_json_path, 'r', encoding='utf-8') as f:
            tax_data = json.load(f)
            
        self.mapping = tax_data['mapping']
        
        # 2. 构建一个 tensor 查找表: 输入子类ID，输出大类ID
        self.class2super = torch.zeros(num_classes, dtype=torch.long)
        for str_id, info in self.mapping.items():
            self.class2super[int(str_id)] = info['super_id']
            
    def forward(self, logits, targets):
        # 基础的交叉熵损失
        base_loss = self.ce_loss(logits, targets)
        
        # 获取模型当前的预测结果 (取概率最大的那个类)
        _, preds = torch.max(logits, dim=1)
        
        # 把族谱表放到跟数据同一块显卡上
        self.class2super = self.class2super.to(targets.device)
        
        # 查表：看看预测的属于哪个大类？真实的属于哪个大类？
        pred_super = self.class2super[preds]
        target_super = self.class2super[targets]
        
        # 默认大家犯错都要挨 1.0 倍的打
        weights = torch.ones_like(targets, dtype=torch.float)
        
        # 🌟 专家降维打击：如果是“同宗同源”的亚类混淆，减轻惩罚 🌟
        sibling_mask = (preds != targets) & (pred_super == target_super)
        weights[sibling_mask] = self.sibling_penalty
        
        # 把权重乘上去，最后求平均
        weighted_loss = base_loss * weights
        return weighted_loss.mean()

# =====================================================================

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
    TAXONOMY_PATH = 'culture_taxonomy_fixed.json' # 绑定的族谱文件
    BATCH_SIZE = 16
    EPOCHS = 20
    LR = 1e-4
    DEVICE = "cuda:0"

    print("📊 正在扫描数据集类别...")
    culture2id, name2id = build_label_dicts(JSON_PATH)
    num_cultures = len(culture2id)
    num_names = len(name2id)
    
    # 训练时：疯狂“折磨”图片，增加泛化能力
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 考试时：端端正正，不加干扰
    val_transform = transforms.Compose([
        transforms.Resize(280),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("📦 正在进行 80/20 数据集严格切分...")
    full_train_dataset = PotteryMultiTaskDataset(JSON_PATH, train_transform, culture2id, name2id)
    full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
    
    indices = list(range(len(full_train_dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
    
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"✅ 训练集(开卷): {len(train_dataset)} 张 | 验证集(闭卷): {len(val_dataset)} 张")

    print("🧠 正在初始化 Swin-v2 双头多任务模型...")
    model = PotteryMultiTaskModel(num_cultures, num_names).to(DEVICE)
    
    # 🌟 启用考古学专属的 Taxonomy Aware Loss 🌟
    print("⚖️ 正在挂载考古学分类树专家损失函数...")
    criterion_culture = TaxonomyAwareLoss(taxonomy_json_path=TAXONOMY_PATH, num_classes=num_cultures, sibling_penalty=0.5)
    criterion_name = nn.CrossEntropyLoss() # 器型保持普通交叉熵
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    print("\n🔥 开始注入领域知识的联合训练！")
    for epoch in range(EPOCHS):
        # ========== 训练阶段 ==========
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        for images, labels_culture, labels_name in loop:
            images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
            
            optimizer.zero_grad()
            preds_culture, preds_name = model(images)
            
            # 双重计算，此时的文化 loss 已经带有长辈包容心了
            loss = criterion_culture(preds_culture, labels_culture) + criterion_name(preds_name, labels_name)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # ========== 闭卷考试阶段 (验证集) ==========
        model.eval()
        val_correct_culture = 0
        val_correct_name = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels_culture, labels_name in val_loader:
                images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
                
                preds_culture, preds_name = model(images)
                
                _, predicted_c = torch.max(preds_culture, 1)
                _, predicted_n = torch.max(preds_name, 1)
                
                val_correct_culture += (predicted_c == labels_culture).sum().item()
                val_correct_name += (predicted_n == labels_name).sum().item()
                val_total += labels_culture.size(0)

        acc_culture = 100 * val_correct_culture / val_total
        acc_name = 100 * val_correct_name / val_total
        
        print(f"🎯 Epoch {epoch+1} 真实成绩 | 文化准确率: {acc_culture:.2f}% | 器型准确率: {acc_name:.2f}%\n")

    print("🎉 训练完成！正在保存搭载了 Taxonomy 知识的模型...")
    # 换个新名字保存，以免覆盖之前的纯净基线
    torch.save(model.state_dict(), "pottery_multitask_swin_taxonomy.pth")

if __name__ == "__main__":
    main()