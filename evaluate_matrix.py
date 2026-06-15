import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import PotteryMultiTaskDataset
from model import PotteryMultiTaskModel

# ========== 字体配置，防止中文变方块 ==========
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei'] # 指定文泉驿字体
plt.rcParams['axes.unicode_minus'] = False              # 正常显示负号

def main():
    JSON_PATH = 'pottery_dataset_index.json'
    MODEL_WEIGHTS = 'pottery_multitask_swin_real.pth'
    DEVICE = "cuda:0"

    print("📊 加载标签字典...")
    with open('label_maps.json', 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    culture2id = label_maps['culture2id']
    name2id = label_maps['name2id']
    
    id2culture = {v: k for k, v in culture2id.items()}
    id2name = {v: k for k, v in name2id.items()}

    val_transform = transforms.Compose([
        transforms.Resize(280),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
    indices = list(range(len(full_val_dataset)))
    _, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
    val_dataset = Subset(full_val_dataset, val_indices)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    print("🧠 加载模型权重...")
    model = PotteryMultiTaskModel(len(culture2id), len(name2id)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, weights_only=True))
    model.eval()

    all_true_culture, all_pred_culture = [], []
    all_true_name, all_pred_name = [], []

    print("⏳ 正在进行全量闭卷考试并收集错题...")
    with torch.no_grad():
        for images, labels_culture, labels_name in val_loader:
            images = images.to(DEVICE)
            preds_culture, preds_name = model(images)
            
            _, predicted_c = torch.max(preds_culture, 1)
            _, predicted_n = torch.max(preds_name, 1)
            
            all_true_culture.extend(labels_culture.cpu().numpy())
            all_pred_culture.extend(predicted_c.cpu().numpy())
            all_true_name.extend(labels_name.cpu().numpy())
            all_pred_name.extend(predicted_n.cpu().numpy())

    # ================= 1. 生成【文化】报告与混淆矩阵 =================
    print("\n📝 正在生成 [文化] 详细的分类报告...")
    target_names_culture = [id2culture[i] for i in range(len(culture2id))]
    report_culture = classification_report(
        all_true_culture, all_pred_culture, 
        labels=list(range(len(culture2id))), target_names=target_names_culture, zero_division=0
    )
    with open("classification_report_culture.txt", "w", encoding='utf-8') as f:
        f.write(report_culture)
        
    print("🎨 正在绘制 [文化] 混淆矩阵热力图...")
    cm_culture = confusion_matrix(all_true_culture, all_pred_culture, labels=list(range(len(culture2id))))
    plt.figure(figsize=(24, 20))
    sns.heatmap(cm_culture, annot=False, cmap='Blues', xticklabels=target_names_culture, yticklabels=target_names_culture)
    plt.title('Confusion Matrix - Culture (文化归属)', fontsize=20)
    plt.xlabel('Predicted Culture', fontsize=15)
    plt.ylabel('True Culture', fontsize=15)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.savefig('confusion_matrix_culture.png', dpi=300, bbox_inches='tight')

    # ================= 2. 🌟新增🌟 生成【器型】报告与混淆矩阵 =================
    print("\n📝 正在生成 [器型] 详细的分类报告...")
    target_names_name = [id2name[i] for i in range(len(name2id))]
    report_name = classification_report(
        all_true_name, all_pred_name, 
        labels=list(range(len(name2id))), target_names=target_names_name, zero_division=0
    )
    with open("classification_report_name.txt", "w", encoding='utf-8') as f:
        f.write(report_name)
        
    print("🎨 正在绘制 [器型] 混淆矩阵热力图...")
    cm_name = confusion_matrix(all_true_name, all_pred_name, labels=list(range(len(name2id))))
    plt.figure(figsize=(20, 16)) # 器型只有 50 种，图可以稍微画小一点点
    sns.heatmap(cm_name, annot=False, cmap='Greens', xticklabels=target_names_name, yticklabels=target_names_name)
    plt.title('Confusion Matrix - Shape (器物形态)', fontsize=20)
    plt.xlabel('Predicted Shape', fontsize=15)
    plt.ylabel('True Shape', fontsize=15)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.savefig('confusion_matrix_name.png', dpi=300, bbox_inches='tight')

    print("\n🎉 全部生成完毕！快去查看新的 txt 和 png 文件吧！")

if __name__ == "__main__":
    main()