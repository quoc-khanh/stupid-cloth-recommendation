"""
Multimodal product encoder model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from transformers import BertModel


class MultimodalProductEncoder(nn.Module):
    def __init__(self, bert_model_name: str, vision_feature_dim: int = 2048, text_feature_dim: int = 768, final_feature_dim: int = 512, freeze_vision: bool = True, num_classes: int | None = None):
        super().__init__()
        resnet = resnet50(weights='IMAGENET1K_V1')
        self.vision_encoder = nn.Sequential(*(list(resnet.children())[:-1]))
        if freeze_vision:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        self.text_encoder = BertModel.from_pretrained(bert_model_name)

        fused_dim = vision_feature_dim + text_feature_dim
        self.projection_head = nn.Sequential(
            nn.Linear(fused_dim, final_feature_dim * 2),
            nn.BatchNorm1d(final_feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(final_feature_dim * 2, final_feature_dim)
        )
        
        # Classification head for label prediction
        self.num_classes = num_classes
        if num_classes is not None:
            self.classifier = nn.Linear(vision_feature_dim, num_classes)
        else:
            self.classifier = None

    def forward(self, image, input_ids, attention_mask):
        vision_features = self.vision_encoder(image).squeeze()
        if vision_features.dim() == 1:
            vision_features = vision_features.unsqueeze(0)
        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_output.pooler_output
        fused_features = torch.cat((vision_features, text_features), dim=1)
        final_embedding = self.projection_head(fused_features)
        return F.normalize(final_embedding, p=2, dim=1)
    
    def forward_classify(self, image):
        """Forward pass for classification only (no text needed)"""
        if self.classifier is None:
            raise ValueError("Model was not initialized with num_classes for classification")
        vision_features = self.vision_encoder(image).squeeze()
        if vision_features.dim() == 1:
            vision_features = vision_features.unsqueeze(0)
        return self.classifier(vision_features)
