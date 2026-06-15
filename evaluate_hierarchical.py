# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import json
# import torch
# from torch.utils.data import DataLoader, Subset
# from torchvision import transforms
# from sklearn.model_selection import train_test_split

# from dataset import PotteryMultiTaskDataset
# from model import PotteryMultiTaskModel

# def main():
#     JSON_PATH = 'pottery_dataset_index.json'
#     TAXONOMY_PATH = 'culture_taxonomy_fixed.json'
#     MODEL_WEIGHTS = 'pottery_multitask_swin_taxonomy.pth' # 加载带有知识的模型
#     DEVICE = "cuda:0"

#     print("📊 加载标签和族谱字典...")
#     with open('label_maps.json', 'r', encoding='utf-8') as f:
#         label_maps = json.load(f)
#     culture2id = label_maps['culture2id']
#     name2id = label_maps['name2id']
#     num_cultures = len(culture2id)
    
#     with open(TAXONOMY_PATH, 'r', encoding='utf-8') as f:
#         tax_data = json.load(f)
#     mapping = tax_data['mapping']
    
#     # 构建 子类->大类 的查找表
#     class2super = torch.zeros(num_cultures, dtype=torch.long).to(DEVICE)
#     for str_id, info in mapping.items():
#         class2super[int(str_id)] = info['super_id']

#     # 严格保持闭卷考试的环境不变
#     val_transform = transforms.Compose([
#         transforms.Resize(280),
#         transforms.CenterCrop(256),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])

#     full_val_dataset = PotteryMultiTaskDataset(JSON_PATH, val_transform, culture2id, name2id)
#     indices = list(range(len(full_val_dataset)))
#     _, val_indices = train_test_split(indices, test_size=0.2, random_state=42) # 随机种子42保证卷子一模一样
#     val_dataset = Subset(full_val_dataset, val_indices)
#     val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

#     print("🧠 加载 Taxonomy 模型权重...")
#     model = PotteryMultiTaskModel(len(culture2id), len(name2id)).to(DEVICE)
#     model.load_state_dict(torch.load(MODEL_WEIGHTS, weights_only=True))
#     model.eval()

#     strict_correct = 0
#     super_correct = 0
#     total_samples = 0

#     print("⏳ 正在进行双重标准阅卷...")
#     with torch.no_grad():
#         for images, labels_culture, _ in val_loader:
#             images = images.to(DEVICE)
#             labels_culture = labels_culture.to(DEVICE)
            
#             # 模型预测
#             preds_culture, _ = model(images)
#             _, predicted_c = torch.max(preds_culture, 1)
            
#             # 1. 严格批卷 (78分类一字不差)
#             strict_correct += (predicted_c == labels_culture).sum().item()
            
#             # 2. 宽容大类批卷 (56分类家族对齐)
#             pred_super = class2super[predicted_c]
#             target_super = class2super[labels_culture]
#             super_correct += (pred_super == target_super).sum().item()
            
#             total_samples += labels_culture.size(0)

#     acc_strict = 100 * strict_correct / total_samples
#     acc_super = 100 * super_correct / total_samples

#     print("\n================ 🏆 最终双重评估报告 🏆 ================")
#     print(f"🎯 严格细粒度准确率 (78 分类) : {acc_strict:.2f}%")
#     print(f"🛡️ 宏观族谱大类准确率 (56 分类) : {acc_super:.2f}%")
#     print("========================================================")
#     print("💡 结论：大类准确率与严格准确率之间的差值，正是 Taxonomy Loss 挽救的“同宗亚类混淆”占比！")

# if __name__ == "__main__":
#     main()








#--------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------#--------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------#--------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------





import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split

from dataset import PotteryMultiTaskDataset
from model import PotteryMultiTaskModel

def main():
    JSON_PATH = 'pottery_dataset_index.json'
    TAXONOMY_PATH = 'culture_taxonomy_fixed.json'
    # 🌟 已经替换为你刚炼出来的终极多模态神装权重
    MODEL_WEIGHTS = 'pottery_multitask_swin_distilled.pth' 
    DEVICE = "cuda:0"

    print("📊 加载标签和族谱字典...")
    with open('label_maps.json', 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    culture2id = label_maps['culture2id']
    name2id = label_maps['name2id']
    num_cultures = len(culture2id)
    
    with open(TAXONOMY_PATH, 'r', encoding='utf-8') as f:
        tax_data = json.load(f)
    mapping = tax_data['mapping']
    
    class2super = torch.zeros(num_cultures, dtype=torch.long).to(DEVICE)
    for str_id, info in mapping.items():
        class2super[int(str_id)] = info['super_id']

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

    print("🧠 加载终极多模态蒸馏模型权重...")
    model = PotteryMultiTaskModel(len(culture2id), len(name2id)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, weights_only=True))
    model.eval()

    strict_correct = 0
    super_correct = 0
    total_samples = 0

    print("⏳ 正在进行双重标准阅卷 (严格断开文本外挂)...")
    with torch.no_grad():
        # 🌟 修复点：用 5 个变量来接数据！
        for images, labels_culture, labels_name, input_ids, attention_mask in val_loader:
            images = images.to(DEVICE)
            labels_culture = labels_culture.to(DEVICE)
            
            # 闭卷考试：只传图片给模型，不传 text 相关的 input_ids！
            preds_culture, _ = model(images)
            _, predicted_c = torch.max(preds_culture, 1)
            
            # 1. 严格批卷 (78分类一字不差)
            strict_correct += (predicted_c == labels_culture).sum().item()
            
            # 2. 宽容大类批卷 (56分类家族对齐)
            pred_super = class2super[predicted_c]
            target_super = class2super[labels_culture]
            super_correct += (pred_super == target_super).sum().item()
            
            total_samples += labels_culture.size(0)

    acc_strict = 100 * strict_correct / total_samples
    acc_super = 100 * super_correct / total_samples

    print("\n================ 🏆 终极双重评估报告 🏆 ================")
    print(f"🎯 严格细粒度准确率 (78 分类) : {acc_strict:.2f}%")
    print(f"🛡️ 宏观族谱大类准确率 (56 分类) : {acc_super:.2f}%")
    print("========================================================")

if __name__ == "__main__":
    main()