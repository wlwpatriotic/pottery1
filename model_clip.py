import torch
import torch.nn as nn
from torchvision.models import swin_v2_s, Swin_V2_S_Weights
from transformers import ChineseCLIPModel

class PotteryMultiTaskModelCLIP(nn.Module):
    def __init__(self, num_cultures, num_names):
        super().__init__()
        # 1. 视觉主干网络: Swin-v2 (保持不变，作为你的学徒)
        self.backbone = swin_v2_s(weights=Swin_V2_S_Weights.DEFAULT)
        in_features = self.backbone.head.in_features # 768 维
        self.backbone.head = nn.Identity()

        # 2. 🌟 核心替换：加载 Chinese-CLIP 的文本大脑
        print("📜 正在加载 Chinese-CLIP (OFA-Sys) 的图文原生对齐文本塔...")
        clip_model = ChineseCLIPModel.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
        
        # 我们只剥离出它的文本处理部分和文本投影层
        self.text_model = clip_model.text_model
        self.text_projection = clip_model.text_projection

        # ⚠️ 极其关键：释放不需要的 CLIP 视觉塔，为你省下几个 G 的显存！
        del clip_model.vision_model
        del clip_model.visual_projection

        # CLIP Base 版本的文本投影最终维度是 512 维 (而之前的 BERT 是 768 维)
        text_embed_dim = 512

        # 3. 视觉投影层 (将 Swin 的 768 维降维到 CLIP 的 512 维多模态空间进行蒸馏对齐)
        self.vis_proj = nn.Sequential(
            nn.Linear(in_features, text_embed_dim),
            nn.GELU(),
            nn.Linear(text_embed_dim, text_embed_dim)
        )

        # 4. 任务分类头
        self.culture_head = nn.Linear(in_features, num_cultures)
        self.name_head = nn.Linear(in_features, num_names)

    def forward(self, images, input_ids=None, attention_mask=None):
        # 视觉特征提取 (768维)
        vis_feat = self.backbone(images)

        # 输出分类结果
        out_culture = self.culture_head(vis_feat)
        out_name = self.name_head(vis_feat)

        # 如果是验证阶段（没有文本输入），直接返回分类结果
        if input_ids is None or attention_mask is None:
            return out_culture, out_name

        # 🌟 训练阶段：跨模态特征蒸馏 (换成 CLIP 的提取逻辑)
        # 获取 CLIP 的文本特征
        # text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        # pooled_output = text_outputs[1] # 取出 [CLS] 对应的特征
        # text_feat = self.text_projection(pooled_output) # 投影到 512 维联合空间

        # 🌟 获取 CLIP 的文本特征 (完美兼容所有版本的 transformers)
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        
        # 安全提取 [CLS] 特征：如果有 pooler_output 就用它，没有就直接取第一层的第 0 个 Token (即 [CLS])
        if hasattr(text_outputs, 'pooler_output') and text_outputs.pooler_output is not None:
            pooled_output = text_outputs.pooler_output
        else:
            pooled_output = text_outputs.last_hidden_state[:, 0, :]
            
        text_feat = self.text_projection(pooled_output) # 投影到 512 维联合空间

        # 将 Swin 的视觉特征也投影到 512 维联合空间，准备算 Cosine Loss
        vis_proj_feat = self.vis_proj(vis_feat)

        return out_culture, out_name, vis_proj_feat, text_feat