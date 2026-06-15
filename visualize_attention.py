# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import numpy as np
# import cv2
# import json

# # 导入极其权威的特征可视化库
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# from pytorch_grad_cam.utils.image import show_cam_on_image

# from model import PotteryMultiTaskModel

# # =================================================================
# # 🌟 核心黑科技 1：单任务包裹器 (Task Wrapper)
# # 告诉 Grad-CAM，我们现在只关心“文化(Culture)”这个头的推理过程
# # =================================================================
# class CultureFocusWrapper(nn.Module):
#     def __init__(self, multi_task_model):
#         super().__init__()
#         self.model = multi_task_model
        
#     def forward(self, x):
#         # 闭卷考试模式，只传图片，不传文字
#         out_culture, _ = self.model(x)
#         return out_culture

# # =================================================================
# # 🌟 核心黑科技 2：Swin Transformer 维度转换器
# # Swin 内部特征是 (Batch, H, W, Channels)，我们要把它转成常规的 (Batch, Channels, H, W)
# # =================================================================
# def swin_reshape_transform(tensor):
#     # tensor shape is [B, H, W, C]
#     result = tensor.permute(0, 3, 1, 2)
#     return result

# def main():
#     DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
#     MODEL_WEIGHTS = 'pottery_multitask_swin_clean.pth' # 你的终极神装模型
    
#     # 🎯 请在这里填入你想测试的一张彩陶图片的路径！(从你的数据集里随便挑一张纹饰好看的)
#     TEST_IMAGE_PATH = 'pottery_cleaned_data/中国出土彩陶全集-上海江苏浙江等卷/cleansed_1. 罐.jpg'  # <--- 修改这里！！！
    
#     print("🧠 正在加载含有文字蒸馏记忆的最强大脑...")
#     with open('label_maps.json', 'r', encoding='utf-8') as f:
#         label_maps = json.load(f)
#     culture2id = label_maps['culture2id']
#     id2culture = {v: k for k, v in culture2id.items()}
    
#     # 加载模型
#     base_model = PotteryMultiTaskModel(len(culture2id), len(label_maps['name2id'])).to(DEVICE)
#     base_model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE, weights_only=True))
#     base_model.eval()
    
#     # 给模型穿上单任务外套
#     model = CultureFocusWrapper(base_model)
    
#     # 🔍 定位视觉神经元：我们瞄准 Swin-v2 倒数第一个 Block 的归一化层
#     target_layers = [base_model.backbone.features[-1][-1].norm2]
    
#     print("🔬 正在组装 Grad-CAM 显微镜...")
#     cam = GradCAM(model=model, 
#                   target_layers=target_layers, 
#                   reshape_transform=swin_reshape_transform)
    
#     # ================= 数据预处理 =================
#     print(f"🖼️ 正在分析图片: {TEST_IMAGE_PATH}")
#     # 1. 准备给肉眼看的底图 (0~1 之间的浮点数)
#     rgb_img = Image.open(TEST_IMAGE_PATH).convert('RGB')
#     rgb_img_resized = rgb_img.resize((256, 256))
#     rgb_img_float = np.float32(rgb_img_resized) / 255.0
    
#     # 2. 准备给模型吃的 Tensor
#     transform = transforms.Compose([
#         transforms.Resize(280),
#         transforms.CenterCrop(256),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])
#     input_tensor = transform(rgb_img).unsqueeze(0).to(DEVICE)
    
#     # ================= 让模型先猜一下 =================
#     with torch.no_grad():
#         output = model(input_tensor)
#         predicted_idx = output.argmax(dim=1).item()
#         predicted_culture = id2culture[predicted_idx]
#         print(f"💡 模型第一直觉认为这件文物属于: 【{predicted_culture}】")

#     # ================= 提取热力图 =================
#     # targets=None 表示默认追踪模型预测出来的那个类别的注意力
#     grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    
#     # 将红黄色的热力图叠加到原图上
#     cam_image = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    
#     # 保存结果
#     output_filename = f"attention_{predicted_culture}.jpg"
#     Image.fromarray(cam_image).save(output_filename)
#     print(f"🎉 成功！注意力热力图已保存为: {output_filename}")
#     print("👉 快打开图片看看模型到底盯住了哪里！")

# if __name__ == "__main__":
#     main()








#------------------------------------------------------------------------------------------------------------------------------------------------------




import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import json

# 导入极其权威的特征可视化库
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from model import PotteryMultiTaskModel

# =================================================================
# 🌟 核心黑科技 1：单任务包裹器 (Task Wrapper)
# 告诉 Grad-CAM，我们现在只关心“文化(Culture)”这个头的推理过程
# =================================================================
class CultureFocusWrapper(nn.Module):
    def __init__(self, multi_task_model):
        super().__init__()
        self.model = multi_task_model
        
    def forward(self, x):
        # 闭卷考试模式，只传图片，不传文字
        out_culture, _ = self.model(x)
        return out_culture

# =================================================================
# 🌟 核心黑科技 2：Swin Transformer 维度转换器
# Swin 内部特征是 (Batch, H, W, Channels)，我们要把它转成常规的 (Batch, Channels, H, W)
# =================================================================
def swin_reshape_transform(tensor):
    # tensor shape is [B, H, W, C]
    result = tensor.permute(0, 3, 1, 2)
    return result

def main():
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # 🎯 确保这里使用的是你刚刚炼出来的【无背景纯净版权重】
    MODEL_WEIGHTS = 'pottery_multitask_swin_clean.pth' 
    
    # 🎯 请在这里填入你刚刚用 rembg 抠好的【纯黑底彩陶图片】的路径！
    TEST_IMAGE_PATH = 'pottery_cleaned_data/中国出土彩陶全集-河北内蒙古辽宁卷/cleansed_143. 鬲.jpg'  # <--- 修改这里！！！
    
    print("🧠 正在加载纯净版最强大脑...")
    with open('label_maps.json', 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    culture2id = label_maps['culture2id']
    id2culture = {v: k for k, v in culture2id.items()}
    
    # 加载模型
    base_model = PotteryMultiTaskModel(len(culture2id), len(label_maps['name2id'])).to(DEVICE)
    base_model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE, weights_only=True))
    base_model.eval()
    
    # 给模型穿上单任务外套
    model = CultureFocusWrapper(base_model)
    
    # 🔍 定位视觉神经元：我们瞄准 Swin-v2 倒数第一个 Block 的归一化层
    target_layers = [base_model.backbone.features[-1][-1].norm2]
    
    print("🔬 正在组装 Grad-CAM 显微镜...")
    cam = GradCAM(model=model, 
                  target_layers=target_layers, 
                  reshape_transform=swin_reshape_transform)
    
    # ================= 数据预处理 =================
    print(f"🖼️ 正在分析图片: {TEST_IMAGE_PATH}")
    # 1. 准备给肉眼看的底图 (0~1 之间的浮点数)
    rgb_img = Image.open(TEST_IMAGE_PATH).convert('RGB')
    rgb_img_resized = rgb_img.resize((256, 256))
    rgb_img_float = np.float32(rgb_img_resized) / 255.0
    
    # 2. 准备给模型吃的 Tensor
    transform = transforms.Compose([
        transforms.Resize(280),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(rgb_img).unsqueeze(0).to(DEVICE)
    
    # ================= 让模型先猜一下 =================
    with torch.no_grad():
        output = model(input_tensor)
        predicted_idx = output.argmax(dim=1).item()
        predicted_culture = id2culture[predicted_idx]
        print(f"💡 模型第一直觉认为这件文物属于: 【{predicted_culture}】")

    # ================= 提取热力图 (带物体掩码消偏) =================
    # 1. 正常计算出包含背景负信号噪声的热力图
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    
    # 2. 🌟 核心修复：生成纯净物体掩码 (Object Mask)
    # 识别去背景后的纯黑区域 (RGB和极小)，将其设为 0，器物本体设为 1
    gray_img_sum = rgb_img_float.sum(axis=2)
    object_mask = (gray_img_sum > 0.05).astype(np.float32) 
    
    # 3. 🌟 切除背景热力：用掩码强行屏蔽掉背景上的“零像素高频激活”
    masked_cam = grayscale_cam * object_mask
    
    # 将红黄色的纯净热力图叠加到原图上
    cam_image = show_cam_on_image(rgb_img_float, masked_cam, use_rgb=True)
    
    # 保存结果
    output_filename = f"attention_pure_{predicted_culture}.jpg"
    Image.fromarray(cam_image).save(output_filename)
    print(f"🎉 成功！纯净版注意力热力图已保存为: {output_filename}")
    print("👉 快打开图片看看，这次的红云绝对死死咬在陶罐花纹上！")

if __name__ == "__main__":
    main()