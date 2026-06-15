import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from collections import defaultdict

from dataset import PotteryMultiTaskDataset
from model import PotteryMultiTaskModel

def main():
    # 🌟 核心配置
    JSON_PATH = 'pottery_dataset_index_nobg.json'
    MODEL_WEIGHTS = 'pottery_multitask_swin_clean.pth'
    LABEL_MAPS_PATH = 'label_maps.json'
    DEVICE = "cuda:0"
    BATCH_SIZE = 16

    print("📊 正在加载标签映射和数据集...")
    with open(LABEL_MAPS_PATH, 'r', encoding='utf-8') as f:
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

    # 加载完整数据集进行最终评估
    dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
    # 我们依然保持 80/20 划分，只评估验证集，以保证结果的科学性（非过拟合数据）
    indices = list(range(len(dataset)))
    _, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
    val_subset = Subset(dataset, val_indices)
    loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"🧠 正在加载纯净版模型权重: {MODEL_WEIGHTS}")
    model = PotteryMultiTaskModel(len(culture2id), len(name2id)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()

    # 初始化统计变量
    total_samples = 0
    correct_culture = 0
    correct_name = 0
    
    # 🌟 卷别统计：记录不同卷的表现
    volume_stats = defaultdict(lambda: {"total": 0, "c_correct": 0, "n_correct": 0})

    print("⏳ 正在进行全样本自动化阅卷...")
    with torch.no_grad():
        for i, (images, labels_c, labels_n, _, _) in enumerate(tqdm(loader)):
            images = images.to(DEVICE)
            labels_c = labels_c.to(DEVICE)
            labels_n = labels_n.to(DEVICE)

            preds_c, preds_n = model(images)
            _, pred_c = torch.max(preds_c, 1)
            _, pred_n = torch.max(preds_n, 1)

            # 更新总体数据
            correct_culture += (pred_c == labels_c).sum().item()
            correct_name += (pred_n == labels_n).sum().item()
            
            # 更新卷别数据
            for j in range(len(labels_c)):
                idx = val_indices[i * BATCH_SIZE + j]
                # 从原始数据读取路径，提取卷名
                img_path = dataset.data[idx]['images'][0]
                volume_name = img_path.split('/')[1] # 这里的索引需根据你实际文件夹结构调整
                
                volume_stats[volume_name]["total"] += 1
                if pred_c[j] == labels_c[j]:
                    volume_stats[volume_name]["c_correct"] += 1
                if pred_n[j] == labels_n[j]:
                    volume_stats[volume_name]["n_correct"] += 1
            
            total_samples += labels_c.size(0)

    # 打印最终报告
    print("\n" + "="*50)
    print("🏆 【中国出土彩陶全集】纯净模型最终评估报告")
    print("="*50)
    print(f"📈 总体样本数: {total_samples}")
    print(f"🏺 文化断代准确率 (Culture Acc): {100 * correct_culture / total_samples:.2f}%")
    print(f"📐 器型识别准确率 (Shape Acc):   {100 * (correct_culture + correct_name - correct_culture) / total_samples:.2f}%") 
    # 修正上面的逻辑显示
    final_c_acc = 100 * correct_culture / total_samples
    final_n_acc = 100 * (sum(v["n_correct"] for v in volume_stats.values())) / total_samples
    
    print(f"🏺 文化断代准确率 (Culture Acc): {final_c_acc:.2f}%")
    print(f"📐 器型识别准确率 (Shape Acc):   {final_n_acc:.2f}%")
    
    print("\n分卷细化表现 (Volume Analysis):")
    print("-" * 30)
    for vol, stats in volume_stats.items():
        v_c_acc = 100 * stats["c_correct"] / stats["total"]
        v_n_acc = 100 * stats["n_correct"] / stats["total"]
        print(f"[{vol}]")
        print(f"  样本数: {stats['total']} | 文化准度: {v_c_acc:.2f}% | 器型准度: {v_n_acc:.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()