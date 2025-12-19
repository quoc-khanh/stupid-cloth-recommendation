"""
Các tiện ích hỗ trợ huấn luyện và đánh giá mô hình.
Bao gồm: Tạo bộ ba (Triplets), vòng lặp huấn luyện, trích xuất đặc trưng và tính toán Recall.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity


def get_triplets(embeddings, labels):
    """
    Tạo các bộ ba (Anchor, Positive, Negative) để huấn luyện mô hình theo phương pháp Metric Learning.
    - Anchor: Mẫu truy vấn.
    - Positive: Mẫu cùng loại với Anchor.
    - Negative: Mẫu khác loại với Anchor.
    """
    triplets = []
    labels_np = labels.cpu().numpy()
    for label in np.unique(labels_np):
        pos_idx = np.where(labels_np == label)[0]
        neg_idx = np.where(labels_np != label)[0]
        
        # Cần ít nhất 2 mẫu cùng loại để tạo cặp (Anchor, Positive) 
        # và 1 mẫu khác loại làm Negative
        if len(pos_idx) < 2 or len(neg_idx) < 1:
            continue
            
        for i in range(len(pos_idx)):
            a = pos_idx[i]
            p = pos_idx[(i + 1) % len(pos_idx)] # Lấy mẫu kế tiếp trong cùng nhóm
            n = np.random.choice(neg_idx)      # Chọn ngẫu nhiên một mẫu khác nhóm
            triplets.append((embeddings[a], embeddings[p], embeddings[n]))
    return triplets



def train_one_epoch(model, dataloader, optimizer, criterion, device, use_classification=False, class_weight=0.5):
    """
    Huấn luyện mô hình trong một Epoch với tùy chọn học đa nhiệm (Multi-task learning).
    Args:
        use_classification: Nếu True, kết hợp cả Triplet Loss và CrossEntropy Loss (Phân loại).
        class_weight: Trọng số điều chỉnh tầm quan trọng của nhiệm vụ phân loại.
    """
    model.train()
    total_loss = 0
    total_triplet_loss = 0
    total_class_loss = 0
    
    classification_criterion = nn.CrossEntropyLoss() if use_classification else None
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # 1. Tính toán Embeddings và Triplet Loss (Nhiệm vụ tìm kiếm)
        embeddings = model(images, input_ids, attention_mask)
        triplets = get_triplets(embeddings, labels)
        
        loss = 0
        if len(triplets) > 0:
            anchors, positives, negatives = zip(*triplets)
            triplet_loss = criterion(torch.stack(anchors), torch.stack(positives), torch.stack(negatives))
            loss += triplet_loss
            total_triplet_loss += triplet_loss.item()
        
        # 2. Tính toán Classification Loss (Nhiệm vụ phân loại)
        if use_classification and model.classifier is not None:
            logits = model.forward_classify(images)
            class_loss = classification_criterion(logits, labels)
            # Tổng hợp lỗi: L = L_triplet + w * L_classification
            loss += class_weight * class_loss
            total_class_loss += class_loss.item()
        
        if loss != 0:
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    
    n_batches = len(dataloader) if len(dataloader) > 0 else 1
    metrics = {
        'total_loss': total_loss / n_batches,
        'triplet_loss': total_triplet_loss / n_batches,
        'classification_loss': total_class_loss / n_batches if use_classification else 0
    }
    return metrics


@torch.no_grad()
def get_all_embeddings(model, dataloader, device):
    """
    Duyệt qua toàn bộ tập dữ liệu để trích xuất các vector đặc trưng (Embeddings).
    Thường dùng để nạp vào cơ sở dữ liệu vector sau khi huấn luyện xong.
    """
    model.eval()
    all_embeddings, all_product_ids, all_labels = [], [], []
    for batch in tqdm(dataloader, desc="Extracting Embeddings"):
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        embeddings = model(images, input_ids, attention_mask)
        
        all_embeddings.append(embeddings.cpu())
        all_product_ids.extend(batch['product_id'])
        all_labels.extend(batch['label'].tolist())
        
    return torch.cat(all_embeddings), all_product_ids, np.array(all_labels)


@torch.no_grad()
def evaluate_classification(model, dataloader, device):
    """Đánh giá độ chính xác (Accuracy) của nhiệm vụ phân loại sản phẩm."""
    model.eval()
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc="Evaluating Classification"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        if model.classifier is not None:
            logits = model.forward_classify(images)
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def simple_recall_at_k(all_embeddings, all_ids, all_labels, k=10, num_queries=100):
    """
    Tính chỉ số Recall@K: Tỉ lệ các truy vấn mà trong Top K kết quả trả về có ít nhất 
    một sản phẩm cùng loại với mẫu truy vấn.
    """
    similarity_matrix = cosine_similarity(all_embeddings.numpy())
    labeled_indices = np.where(all_labels > 0)[0]
    
    if len(labeled_indices) == 0:
        return 0.0
        
    # Chọn ngẫu nhiên một số mẫu để làm truy vấn kiểm tra
    query_indices = np.random.choice(labeled_indices, size=min(num_queries, len(labeled_indices)), replace=False)
    hits_at_k = 0
    
    for qi in query_indices:
        sim_scores = similarity_matrix[qi]
        # Sắp xếp giảm dần theo độ tương đồng, bỏ qua chính nó (vị trí đầu tiên)
        top_k = np.argsort(sim_scores)[::-1][1:k+1]
        # Kiểm tra xem có mẫu nào trong Top K cùng nhãn với Anchor không
        hits_at_k += int(np.sum(all_labels[top_k] == all_labels[qi]) > 0)
        
    return hits_at_k / len(query_indices)


def build_optimizer(model, lr: float = 1e-4):
    """Khởi tạo bộ tối ưu hóa Adam."""
    return Adam(model.parameters(), lr=lr)


def build_triplet_loss(margin: float = 0.5):
    """
    Khởi tạo hàm mất mát TripletMarginLoss.
    Margin quy định khoảng cách tối thiểu mà Negative phải xa hơn Positive so với Anchor.
    """
    return nn.TripletMarginLoss(margin=margin, p=2)