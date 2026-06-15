import torch
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizer
from PotteryModel import PotteryMultiModalNet
from PotteryDataset import PotteryDataset
import torch.nn.functional as F

def predict_pottery(img_path, description, model_path, json_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 重新获取文化标签映射 (确保索引一致)
    dataset = PotteryDataset(json_path)
    idx_to_culture = {i: name for name, i in dataset.culture_to_idx.items()}
    num_cultures = len(dataset.cultures)

    # 2. 初始化模型并加载权重
    model = PotteryMultiModalNet(num_cultures=num_cultures).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. 图像预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(img_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 4. 文本预处理
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    encoded = tokenizer(description, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)

    # 5. 执行推理
    with torch.no_grad():
        logits = model(image_tensor, encoded['input_ids'], encoded['attention_mask'])
        probs = F.softmax(logits, dim=1) # 转化为概率
        
        # 获取概率最高的前 5 名
        topk_probs, topk_indices = torch.topk(probs, 5)

    print(f"\n--- Case Study 结果 ---")
    print(f"输入路径: {img_path}")
    print(f"专家描述: {description[:50]}...")
    print("-" * 30)
    for i in range(5):
        prob = topk_probs[0][i].item() * 100
        culture = idx_to_culture[topk_indices[0][i].item()]
        print(f"Top {i+1}: {culture} ({prob:.2f}%)")

if __name__ == '__main__':
    # 这里填入你想测试的图片路径和描述
    test_img = "/workspace/pottery/提取结果_pic/中国出土彩陶全集-安徽江西湖北等卷/8. 盘_1.jpg"
    test_desc = "泥质黄褐陶。直口微敛，圆唇，弧腹，浅盘，矮圈足。器表遍施红衣，多已脱落。"
    
    predict_pottery(
        img_path=test_img,
        description=test_desc,
        model_path='best_pottery_model.pth',
        json_path='pottery_dataset_index.json'
    )