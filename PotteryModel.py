import torch
import torch.nn as nn
from torchvision import models
from transformers import BertModel

class PotteryMultiModalNet(nn.Module):
    """
    双流多模态网络 (图文融合)
    结合 ResNet50 (图像) 和 BERT (文本)
    """
    def __init__(self, num_cultures):
        super(PotteryMultiModalNet, self).__init__()
        
        # 1. 视觉分支：ResNet50
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.vision_ftrs = self.resnet.fc.in_features  # 2048
        self.resnet.fc = nn.Identity() # 剥离原来的分类头
        
        # 2. 文本分支：BERT
        self.bert = BertModel.from_pretrained('bert-base-chinese')
        self.text_ftrs = self.bert.config.hidden_size # 768
        
        # 3. 融合分类头 (2048 + 768 = 2816)
        self.classifier = nn.Sequential(
            nn.Linear(self.vision_ftrs + self.text_ftrs, 1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, num_cultures)
        )

    def forward(self, images, input_ids, attention_mask):
        # 提取图像特征
        v_features = self.resnet(images) # [batch_size, 2048]
        
        # 提取文本特征 (取 [CLS] token 的输出)
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        t_features = bert_outputs.pooler_output # [batch_size, 768]
        
        # 拼接特征
        combined_features = torch.cat((v_features, t_features), dim=1) # [batch_size, 2816]
        
        # 分类
        logits = self.classifier(combined_features)
        return logits


class PotteryVisionOnlyNet(nn.Module):
    """
    纯视觉单模态网络 (Baseline / 消融实验用)
    只输入图片，不输入文本，通过 ResNet50 提取 2048 维特征后直接分类
    """
    def __init__(self, num_cultures):
        super(PotteryVisionOnlyNet, self).__init__()
        
        # 1. 加载预训练的 ResNet50 视觉骨干
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # 2. 剥离原版 ResNet50 的分类头，暴露 2048 维的特征池
        num_ftrs = self.resnet.fc.in_features  # 2048
        self.resnet.fc = nn.Identity()
        
        # 3. 建立专门用于彩陶的纯视觉分类头
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_cultures)
        )

    def forward(self, image):
        # 只需要看图，提取特征
        img_features = self.resnet(image)
        # 直接拿图像特征去猜类别
        logits = self.classifier(img_features)
        return logits