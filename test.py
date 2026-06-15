from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import numpy as np
import torch

# 1. 加载模型和权重
model = PotteryMultiTaskModel(num_cultures=78, num_names=50)
model.load_state_dict(torch.load('pottery_multitask_swin_distilled.pth', map_location='cpu'))
model.eval()

# 2. 定位最后一层特征图（以 Swin Transformer 为例，通常是 norm 层或最后一个 block 的输出）
# 注意：这需要根据 Swin 模型的具体结构找到最后一层层特征
target_layers = [model.backbone.layers[-1].blocks[-1].norm1] 

# 3. 初始化 Grad-CAM 对象
cam = GradCAM(model=model, target_layers=target_layers, use_cuda=False)

# 4. 加载图片并预处理
img_path = './提取结果_pic/中国出土彩陶全集-安徽江西湖北等卷/1. 盆.jpg'
rgb_img = np.array(Image.open(img_path).convert('RGB')).astype(np.float32) / 255.0
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(256),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(Image.fromarray((rgb_img * 255).astype(np.uint8))).unsqueeze(0)

# 5. 指定要可视化的分类目标 (这里可视化“文化”分类)
# 假设真实标签是 culture2id['仰韶文化'] = 1
targets = [ClassifierOutputTarget(1)]

# 6. 计算热力图
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

# 7. 将热力图叠加到原图上
cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

# 8. 保存或显示结果
Image.fromarray(cam_image).save('gradcam_result.jpg')