#!/usr/bin/env python3
"""
Giao diện dòng lệnh (CLI) để huấn luyện mô hình Recommender đa phương thức và xuất vector embeddings.
Hỗ trợ huấn luyện đa nhiệm (Multi-task learning) kết hợp tìm kiếm tương đồng và phân loại.
"""
import os
import argparse
import torch
import pandas as pd
from src.dataset import get_dataloaders
from src.model import MultimodalProductEncoder
from src.training import (
    train_one_epoch, get_all_embeddings, build_optimizer, 
    build_triplet_loss, simple_recall_at_k, evaluate_classification
)


def parse_args():
    """Thiết lập cấu hình huấn luyện qua dòng lệnh."""
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default='/home/tran-dam-quoc-khanh/Documents/CV/data_clothing')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--final_dim', type=int, default=512) # Kích thước vector đặc trưng cuối cùng
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--bert_model', type=str, default='bert-base-uncased')
    p.add_argument('--margin', type=float, default=0.5) # Khoảng cách lề cho Triplet Loss
    p.add_argument('--out_dir', type=str, default='artifacts')
    
    # Cấu hình huấn luyện đa nhiệm (Multi-task)
    p.add_argument('--use_classification', action='store_true', help='Bật huấn luyện kèm phân loại')
    p.add_argument('--class_weight', type=float, default=0.5, help='Trọng số cho classification loss')
    
    # Cấu hình dừng sớm (Early Stopping) để tránh Overfitting
    p.add_argument('--early_stopping_patience', type=int, default=5, help='Số epoch chờ đợi trước khi dừng')
    p.add_argument('--early_stopping_delta', type=float, default=0.001, help='Mức cải thiện tối thiểu')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Đang sử dụng thiết bị: {device}")
    print(f"Thư mục dữ liệu: {args.data_root}")

    # 1. Khởi tạo DataLoaders tùy theo bộ dữ liệu (Quần áo hoặc Thương mại điện tử gốc)
    if 'clothing' in args.data_root:
        csv_file = os.path.join(args.data_root, 'images.csv')
        img_folder = os.path.join(args.data_root, 'images_compressed')
        
        df = pd.read_csv(csv_file)
        num_classes = df['prdtypecode'].nunique()
        print(f"Phát hiện {num_classes} lớp sản phẩm quần áo")
        
        train_dl, test_dl, all_dl, all_data = get_dataloaders(
            x_train_file=csv_file,
            y_train_file=None,
            x_test_file=csv_file,
            image_train_folder=img_folder,
            image_test_folder=img_folder,
            batch_size=args.batch_size,
            image_size=args.image_size,
            max_length=args.max_length,
            bert_model_name=args.bert_model,
            train_sample_frac=0.8
        )
    else:
        # Xử lý cho bộ dữ liệu thương mại điện tử gốc
        num_classes = None
        # ... (Thiết lập đường dẫn tương tự bài trước)

    # 2. Khởi tạo mô hình mã hóa đa phương thức
    model = MultimodalProductEncoder(
        bert_model_name=args.bert_model,
        final_feature_dim=args.final_dim,
        num_classes=num_classes if args.use_classification else None
    ).to(device)
    
    

    # 3. Định nghĩa hàm mất mát (Loss) và bộ tối ưu (Optimizer)
    criterion = build_triplet_loss(margin=args.margin)
    optimizer = build_optimizer(model, lr=args.lr)

    # Biến theo dõi Early Stopping
    best_loss = float('inf')
    best_accuracy = 0.0
    patience_counter = 0
    best_model_state = None
    
    print(f"\nBắt đầu huấn luyện với Early Stopping...")
    print("=" * 80)

    # 4. Vòng lặp huấn luyện chính
    for epoch in range(args.epochs):
        metrics = train_one_epoch(
            model, train_dl, optimizer, criterion, device,
            use_classification=args.use_classification,
            class_weight=args.class_weight
        )
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Tổng Loss: {metrics['total_loss']:.4f}")
        
        if args.use_classification:
            print(f"  Triplet Loss: {metrics['triplet_loss']:.4f}")
            print(f"  Classification Loss: {metrics['classification_loss']:.4f}")
            
            # Đánh giá độ chính xác phân loại trên tập test
            train_acc = evaluate_classification(model, train_dl, device)
            test_acc = evaluate_classification(model, test_dl, device)
            print(f"  Độ chính xác Train: {train_acc:.4f} | Test: {test_acc:.4f}")
            
            # Logic dừng sớm dựa trên độ chính xác Test
            current_metric = test_acc
            improved = current_metric > (best_accuracy + args.early_stopping_delta)
            
            if improved:
                best_accuracy = current_metric
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"  ✓ Đã đạt độ chính xác tốt nhất mới: {best_accuracy:.4f}")
            else:
                patience_counter += 1
                print(f"  Không cải thiện (Patience: {patience_counter}/{args.early_stopping_patience})")
        else:
            # Logic dừng sớm dựa trên Loss nếu không phân loại
            current_metric = metrics['total_loss']
            improved = current_metric < (best_loss - args.early_stopping_delta)
            
            if improved:
                best_loss = current_metric
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"  ✓ Đã đạt Loss thấp nhất mới: {best_loss:.4f}")
            else:
                patience_counter += 1
        
        if patience_counter >= args.early_stopping_patience:
            print("\nKích hoạt Early Stopping! Dừng huấn luyện để tránh quá tải.")
            break
    
    # 5. Khôi phục lại trạng thái tốt nhất của mô hình trước khi xuất dữ liệu
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Đã khôi phục trọng số mô hình tốt nhất.")

    # 6. Trích xuất Embeddings và đánh giá khả năng gợi ý (Recall@10)
    emb, ids, labels = get_all_embeddings(model, all_dl, device)
    recall = simple_recall_at_k(emb, ids, labels, k=10, num_queries=100)
    print(f"\nKết quả cuối cùng Recall@10: {recall:.4f}")

    # 7. Lưu trữ kết quả (Model và Embeddings)
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Lưu Database vector để backend sử dụng
    torch.save({
        'embeddings': emb,
        'ids': ids,
        'labels': labels
    }, os.path.join(args.out_dir, 'embedding_db.pt'))
    
    # Lưu trọng số mô hình để backend dự đoán truy vấn mới
    torch.save(model.state_dict(), os.path.join(args.out_dir, 'model_weights.pt'))
    print(f"Đã lưu kết quả vào thư mục {args.out_dir}")


if __name__ == '__main__':
    main()