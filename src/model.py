"""
Kiến trúc mô hình Multimodal Product Encoder.
Kết hợp đặc trưng hình ảnh (Vision) từ ResNet50 và đặc trưng văn bản (Text) từ BERT 
để tạo ra một vector định danh chung (Unified Embedding) cho sản phẩm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from transformers import BertModel


class MultimodalProductEncoder(nn.Module):
    def __init__(self, bert_model_name: str, vision_feature_dim: int = 2048, 
                 text_feature_dim: int = 768, final_feature_dim: int = 512, 
                 freeze_vision: bool = True, num_classes: int | None = None):
        """
        Khởi tạo mô hình.
        :param bert_model_name: Tên mô hình BERT (ví dụ: 'bert-base-uncased').
        :param vision_feature_dim: Số chiều đầu ra của ResNet50 (mặc định 2048).
        :param text_feature_dim: Số chiều đầu ra của BERT (mặc định 768).
        :param final_feature_dim: Kích thước vector embedding cuối cùng để tìm kiếm.
        :param freeze_vision: Nếu True, sẽ đóng băng trọng số ResNet (không huấn luyện lại phần CNN).
        :param num_classes: Số lượng lớp sản phẩm (nếu muốn dùng để phân loại).
        """
        super().__init__()
        
        # 1. Trích xuất đặc trưng hình ảnh (Vision Encoder)
        # Sử dụng ResNet50 đã được huấn luyện trên ImageNet
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # Bỏ lớp Fully Connected cuối cùng để lấy vector đặc trưng (Pooling layer)
        self.vision_encoder = nn.Sequential(*(list(resnet.children())[:-1]))
        
        if freeze_vision:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        # 2. Trích xuất đặc trưng văn bản (Text Encoder)
        self.text_encoder = BertModel.from_pretrained(bert_model_name)

        # 3. Đầu nối kết hợp (Projection Head)
        # Gộp (Concatenate) đặc trưng Ảnh + Văn bản và đưa qua các lớp Linear để giảm chiều
        fused_dim = vision_feature_dim + text_feature_dim
        self.projection_head = nn.Sequential(
            nn.Linear(fused_dim, final_feature_dim * 2),
            nn.BatchNorm1d(final_feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(final_feature_dim * 2, final_feature_dim)
        )
        
        # 4. Đầu phân loại (Classification Head)
        # Được sử dụng cho pipeline "Classify -> Filter -> Rerank"
        self.num_classes = num_classes
        if num_classes is not None:
            self.classifier = nn.Linear(vision_feature_dim, num_classes)
        else:
            self.classifier = None

    

    def forward(self, image, input_ids, attention_mask):
        """
        Luồng xử lý chính: Tạo vector embedding đa phương thức.
        Trả về vector đã được chuẩn hóa (L2 Normalize) để tính Cosine Similarity.
        """
        # Trích xuất đặc trưng ảnh: [Batch, 2048, 1, 1] -> [Batch, 2048]
        vision_features = self.vision_encoder(image).squeeze()
        if vision_features.dim() == 1:
            vision_features = vision_features.unsqueeze(0)
            
        # Trích xuất đặc trưng văn bản: Lấy Pooler Output từ BERT (đại diện cho cả câu)
        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_output.pooler_output
        
        # Gộp hai vector: [Batch, 2048 + 768]
        fused_features = torch.cat((vision_features, text_features), dim=1)
        
        # Chuyển đổi về không gian vector cuối cùng (Embedding)
        final_embedding = self.projection_head(fused_features)
        
        # Chuẩn hóa vector về độ dài bằng 1
        return F.normalize(final_embedding, p=2, dim=1)
    
    def forward_classify(self, image):
        """
        Luồng xử lý phụ: Chỉ phân loại dựa trên hình ảnh.
        Thường dùng để lọc sản phẩm theo danh mục trước khi tìm kiếm chi tiết.
        """
        if self.classifier is None:
            raise ValueError("Mô hình chưa được khởi tạo với tham số num_classes")
            
        vision_features = self.vision_encoder(image).squeeze()
        if vision_features.dim() == 1:
            vision_features = vision_features.unsqueeze(0)
            
        return self.classifier(vision_features)