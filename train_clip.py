import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ⚠️ 注意这里：导入你原来的 dataset 和刚才新建的 CLIP 模型
# from dataset import PotteryMultiTaskDataset 
from dataset_clip import PotteryMultiTaskDatasetCLIP
from model_clip import PotteryMultiTaskModelCLIP 

# ================= 1. 考古学层级感知损失函数 (一字不改) =================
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
    # 依然使用纯净的抠图数据集，保证公平对比
    JSON_PATH = 'pottery_dataset_index_nobg.json' 
    TAXONOMY_PATH = 'culture_taxonomy_fixed.json'
    BATCH_SIZE = 16
    EPOCHS = 20
    LR = 1e-4
    DEVICE = "cuda:0"

    print("📊 正在初始化纯净多模态数据集...")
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

    # full_train_dataset = PotteryMultiTaskDataset(JSON_PATH, train_transform, culture2id, name2id)
    # full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)

    full_train_dataset = PotteryMultiTaskDatasetCLIP(JSON_PATH, train_transform, culture2id, name2id)
    full_val_dataset = PotteryMultiTaskDatasetCLIP(JSON_PATH, val_transform, culture2id, name2id)
    
    indices = list(range(len(full_train_dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
    
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print("🧠 正在组建最强战队: CLIP(专家文本) + Swin-v2(视觉学徒) ...")
    model = PotteryMultiTaskModelCLIP(num_cultures, num_names).to(DEVICE)
    
    criterion_culture = TaxonomyAwareLoss(taxonomy_json_path=TAXONOMY_PATH, num_classes=num_cultures, sibling_penalty=0.5)
    criterion_name = nn.CrossEntropyLoss()
    criterion_kd = nn.CosineEmbeddingLoss()
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)

    print("\n🔥 跨模态巨兽对决：CLIP 先验知识蒸馏训练正式开始！")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        
        for images, labels_culture, labels_name, input_ids, attention_mask in loop:
            images = images.to(DEVICE)
            labels_culture = labels_culture.to(DEVICE)
            labels_name = labels_name.to(DEVICE)
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            
            optimizer.zero_grad()
            preds_culture, preds_name, vis_proj, text_feat = model(images, input_ids, attention_mask)
            
            loss_cls = criterion_culture(preds_culture, labels_culture) + criterion_name(preds_name, labels_name)
            target_kd = torch.ones(vis_proj.size(0)).to(DEVICE) 
            loss_kd = criterion_kd(vis_proj, text_feat, target_kd)
            
            loss = loss_cls + loss_kd
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item(), kd=loss_kd.item())

        model.eval()
        val_correct_culture = 0
        val_correct_name = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels_culture, labels_name, _, _ in val_loader:
                images, labels_culture, labels_name = images.to(DEVICE), labels_culture.to(DEVICE), labels_name.to(DEVICE)
                
                preds_culture, preds_name = model(images) 
                
                _, predicted_c = torch.max(preds_culture, 1)
                _, predicted_n = torch.max(preds_name, 1)
                
                val_correct_culture += (predicted_c == labels_culture).sum().item()
                val_correct_name += (predicted_n == labels_name).sum().item()
                val_total += labels_culture.size(0)

        acc_culture = 100 * val_correct_culture / val_total
        acc_name = 100 * val_correct_name / val_total
        
        print(f"🎯 Epoch {epoch+1} (CLIP 加持) | 文化准度: {acc_culture:.2f}% | 器型准度: {acc_name:.2f}%\n")

    print("🎉 巅峰对决结束！正在保存 CLIP 版独家权重...")
    torch.save(model.state_dict(), "pottery_multitask_swin_clip.pth")

if __name__ == "__main__":
    main()