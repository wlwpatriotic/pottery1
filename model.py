# # model.py
# import torch.nn as nn
# from torchvision import models

# class PotteryMultiTaskModel(nn.Module):
#     def __init__(self, num_cultures, num_names):
#         super().__init__()
        
#         # 1. 共享的视觉主干网络: Swin Transformer V2 (基础版)
#         # 自动下载经过 ImageNet 预训练的优秀权重
#         self.backbone = models.swin_v2_b(weights=models.Swin_V2_B_Weights.DEFAULT)
        
#         # 获取主干网络输出的特征维度 (Swin-v2-b 的维度通常是 1024)
#         in_features = self.backbone.head.in_features
        
#         # 剥离掉原本用于 ImageNet 的分类头
#         self.backbone.head = nn.Identity()
        
#         # 2. 分支 A：文化分类专家头
#         self.culture_head = nn.Linear(in_features, num_cultures)
        
#         # 3. 分支 B：器型分类专家头
#         self.name_head = nn.Linear(in_features, num_names)

#     def forward(self, x):
#         # 提取共享的图像特征
#         features = self.backbone(x)
        
#         # 兵分两路，分别预测
#         out_culture = self.culture_head(features)
#         out_name = self.name_head(features)
        
#         return out_culture, out_name


#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________








import torch
import torch.nn as nn
from torchvision.models import swin_v2_b, Swin_V2_B_Weights
from transformers import BertModel

class PotteryMultiTaskModel(nn.Module):
    def __init__(self, num_cultures=78, num_names=50):
        super().__init__()
        
        # ================= 1. 视觉主干网络 (Student 学徒) =================
        print("👀 正在加载视觉主干网络 Swin-v2...")
        self.backbone = swin_v2_b(weights=Swin_V2_B_Weights.DEFAULT)
        in_features = self.backbone.head.in_features # Swin-B 默认输出维度是 1024
        self.backbone.head = nn.Identity() # 砍掉原来的单任务分类头
        
        # 两个常规的分类预测头
        self.fc_culture = nn.Linear(in_features, num_cultures)
        self.fc_name = nn.Linear(in_features, num_names)
        
        # ================= 2. 文本大模型 (Teacher 导师) =================
        print("📜 正在加载文本知识导师 BERT...")
        self.text_encoder = BertModel.from_pretrained('bert-base-chinese')
        
        # 🌟 专家降维打击：冻结语言大模型的所有参数
        # 因为 BERT 已经非常懂中文了，我们不想破坏它的脑回路，只向它单向求学
        for param in self.text_encoder.parameters():
            param.requires_grad = False
            
        # ================= 3. 跨模态对齐桥梁 (知识蒸馏器) =================
        # BERT 提取出的文本特征维度是 768，我们要把 1024 维的视觉特征降维对齐
        text_hidden_size = self.text_encoder.config.hidden_size # 768
        
        # 用一个简单的线性层，让视觉特征去尝试匹配文字特征
        self.vision_proj = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Linear(1024, text_hidden_size)
        )

    def forward(self, images, input_ids=None, attention_mask=None):
        # 1. 学徒看图：提取视觉全景特征 [Batch_Size, 1024]
        vis_features = self.backbone(images)
        
        # 2. 学徒作答：常规的文化和器型分类输出
        out_culture = self.fc_culture(vis_features)
        out_name = self.fc_name(vis_features)
        
        # 3. 🚦 动态推理分支 🚦
        # 如果是考场（闭卷考试，只有图没有字），直接交卷！
        if input_ids is None or attention_mask is None:
            return out_culture, out_name
            
        # 如果是在训练场（有图也有专家文字），启动跨模态知识蒸馏！
        with torch.no_grad():
            # 导师审题：BERT 提取文本深度特征 [Batch_Size, 768]
            text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            text_features = text_outputs.pooler_output # 提取整段文字的全局浓缩向量
            
        # 学徒模仿：将视觉特征经过桥梁，投影到与文字相同的 768 维度 [Batch_Size, 768]
        vis_features_proj = self.vision_proj(vis_features)
        
        # 返回分类结果，外加学徒和导师的内部笔记（留给 Loss 函数去对比打分）
        return out_culture, out_name, vis_features_proj, text_features




#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________
#_______________________________________________________________________________________________________________













