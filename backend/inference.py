"""
Dịch vụ Inference (Dự đoán) để tạo vector embeddings từ các truy vấn đa phương thức (hình ảnh + văn bản).
"""
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision import transforms
from transformers import AutoTokenizer
import sys
import os

# Thêm đường dẫn thư mục cha để có thể import module src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.model import MultimodalProductEncoder


class InferenceService:
    def __init__(self, model_path: str = None, bert_model_name: str = 'bert-base-uncased',
                 image_size: int = 224, max_length: int = 128, device: str = None, num_classes: int = None):
        """
        Khởi tạo dịch vụ Inference, tải mô hình và cấu hình tiền xử lý.
        """
        # Tự động chọn GPU nếu có, nếu không dùng CPU
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.image_size = image_size
        self.max_length = max_length
        
        # 1. Khởi tạo kiến trúc mô hình Multimodal (Hình ảnh + Văn bản)
        self.model = MultimodalProductEncoder(bert_model_name=bert_model_name, num_classes=num_classes).to(self.device)
        
        # 2. Tải trọng số (weights) đã huấn luyện nếu có
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                print(f"Đã tải trọng số mô hình từ {model_path}")
            except Exception as e:
                print(f"Cảnh báo: Không thể tải trọng số mô hình: {e}")
        
        # Chuyển mô hình sang chế độ evaluation (đánh giá)
        self.model.eval()
        
        # 3. Định nghĩa quy trình tiền xử lý hình ảnh (Resize, Chuyển tensor, Chuẩn hóa)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # 4. Khởi tạo bộ tách từ (Tokenizer) cho văn bản
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    
    @torch.no_grad()
    def encode_query(self, image_path: str, text: str) -> np.ndarray:
        """
        Tạo vector embedding kết hợp từ cả hình ảnh và văn bản của truy vấn.
        """
        # Xử lý hình ảnh: Nếu lỗi thì tạo ảnh đen trắng thay thế
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Xử lý văn bản: Tokenize và padding/truncation theo độ dài tối đa
        encoded = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Đưa qua mô hình để lấy vector đặc trưng (Embedding)
        embedding = self.model(image_tensor, input_ids, attention_mask)
        return embedding.cpu().numpy()[0]
    
    def compute_similarities(self, query_embedding: np.ndarray, 
                           database_embeddings: np.ndarray) -> np.ndarray:
        """
        Tính toán độ tương đồng Cosine giữa vector truy vấn và toàn bộ database.
        """
        # Chuẩn hóa vector (Normalization)
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        db_norm = database_embeddings / (np.linalg.norm(database_embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Tính Dot Product của các vector đã chuẩn hóa để có Cosine Similarity
        similarities = np.dot(db_norm, query_norm)
        return similarities
    
    @torch.no_grad()
    def classify_image(self, image_path: str) -> tuple:
        """
        Phân loại hình ảnh để biết loại sản phẩm (ví dụ: quần áo, giày dép...).
        Trả về: (ID lớp dự đoán, độ tin cậy).
        """
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Gọi hàm phân loại của mô hình
        logits = self.model.forward_classify(image_tensor)
        probs = F.softmax(logits, dim=1) # Chuyển kết quả sang xác suất (0-1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, predicted_class].item()
        
        return predicted_class, confidence
    
    def compute_text_similarity(self, query_text: str, database_texts: list) -> np.ndarray:
        """
        Chỉ tính toán độ tương đồng giữa văn bản truy vấn và mô tả sản phẩm trong DB.
        """
        # Mã hóa văn bản truy vấn
        query_encoded = self.tokenizer(
            query_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        with torch.no_grad():
            query_text_emb = self.model.text_encoder(
                input_ids=query_encoded['input_ids'].to(self.device),
                attention_mask=query_encoded['attention_mask'].to(self.device)
            ).pooler_output.cpu().numpy()[0]
        
        # Mã hóa danh sách văn bản trong cơ sở dữ liệu (Database)
        db_text_embeddings = []
        for text in database_texts:
            encoded = self.tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            with torch.no_grad():
                text_emb = self.model.text_encoder(
                    input_ids=encoded['input_ids'].to(self.device),
                    attention_mask=encoded['attention_mask'].to(self.device)
                ).pooler_output.cpu().numpy()[0]
            db_text_embeddings.append(text_emb)
        
        db_text_embeddings = np.array(db_text_embeddings)
        
        # Tính Cosine Similarity cho văn bản
        query_norm = query_text_emb / (np.linalg.norm(query_text_emb) + 1e-8)
        db_norm = db_text_embeddings / (np.linalg.norm(db_text_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(db_norm, query_norm)
        return similarities
    
    def get_top_k(self, query_embedding: np.ndarray, database_embeddings: np.ndarray,
                  database_ids: list, k: int = 5) -> list:
        """
        Lấy ra Top-K sản phẩm có độ tương đồng cao nhất.
        """
        similarities = self.compute_similarities(query_embedding, database_embeddings)
        # Sắp xếp giảm dần và lấy K chỉ số đầu tiên
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            results.append({
                'product_id': database_ids[idx],
                'similarity': float(similarities[idx])
            })
        return results
    
    def get_recommendations_with_reranking(self, image_path: str, query_text: str,
                                          database_embeddings: np.ndarray,
                                          database_ids: list, database_labels: list,
                                          database_texts: list, has_description: list = None,
                                          k: int = 5, search_pool_size: int = 30,
                                          image_weight: float = 0.6, text_weight: float = 0.4) -> tuple:
        """
        Quy trình đề xuất 3 giai đoạn (Pipeline): 
        1. Phân loại (Classify) -> 2. Lọc theo nhãn (Filter) -> 3. Tái xếp hạng (Rerank).
        
        Args:
            search_pool_size: Số lượng ứng viên tìm kiếm ban đầu (mặc định: 30)
            k: Số lượng kết quả cuối cùng trả về (chỉ những item có mô tả)
            has_description: Mảng boolean đánh dấu item nào có mô tả
        """
        # Giai đoạn 1: Dự đoán loại sản phẩm của hình ảnh đầu vào
        predicted_label, confidence = self.classify_image(image_path)
        
        # Giai đoạn 2: Chỉ giữ lại các sản phẩm trong database có cùng loại với dự đoán
        label_indices = [i for i, label in enumerate(database_labels) if label == predicted_label]
        
        if len(label_indices) == 0:
            return predicted_label, confidence, []
        
        # Giai đoạn 3a: Tính độ tương đồng hình ảnh cho các ứng viên đã lọc
        query_embedding = self.encode_query(image_path, query_text)
        filtered_embeddings = database_embeddings[label_indices]
        image_similarities = self.compute_similarities(query_embedding, filtered_embeddings)
        
        # Giai đoạn 3b: Tính độ tương đồng văn bản cho các ứng viên đã lọc
        filtered_texts = [database_texts[i] for i in label_indices]
        text_similarities = self.compute_text_similarity(query_text, filtered_texts)
        
        # Giai đoạn 3c: Kết hợp điểm số theo trọng số (Weighted Score)
        combined_scores = image_weight * image_similarities + text_weight * text_similarities
        
        # Lấy Top search_pool_size ứng viên tốt nhất
        pool_size = min(search_pool_size, len(label_indices))
        top_indices_in_filtered = np.argsort(combined_scores)[::-1][:pool_size]
        
        # Lọc chỉ giữ lại những item có mô tả, sau đó lấy top k
        results = []
        for idx in top_indices_in_filtered:
            original_idx = label_indices[idx]
            
            # Nếu có thông tin về description, chỉ thêm item có mô tả
            if has_description is None or has_description[original_idx]:
                results.append({
                    'product_id': database_ids[original_idx],
                    'similarity': float(combined_scores[idx]),
                    'image_similarity': float(image_similarities[idx]),
                    'text_similarity': float(text_similarities[idx])
                })
                
                # Dừng khi đã đủ k kết quả có mô tả
                if len(results) >= k:
                    break
        
        return predicted_label, confidence, results