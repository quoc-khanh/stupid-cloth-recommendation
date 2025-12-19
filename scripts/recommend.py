#!/usr/bin/env python3
"""
Công cụ CLI đơn giản để kiểm tra kết quả gợi ý trực tiếp từ tệp vector embeddings đã lưu.
Thích hợp để kiểm thử nhanh (Testing) mà không cần chạy toàn bộ hệ thống API.
"""
import os
import argparse
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def parse_args():
    """Thiết lập các tham số dòng lệnh."""
    p = argparse.ArgumentParser()
    p.add_argument('--db', type=str, default='artifacts/embedding_db.pt', help='Đường dẫn tới file chứa vector embeddings')
    p.add_argument('--query_id', type=str, required=True, help='ID của sản phẩm muốn dùng làm truy vấn')
    p.add_argument('--top_k', type=int, default=5, help='Số lượng sản phẩm tương đồng muốn hiển thị')
    return p.parse_args()


def main():
    """Luồng xử lý chính của CLI."""
    args = parse_args()
    
    # 1. Kiểm tra sự tồn tại của tệp dữ liệu vector
    if not os.path.exists(args.db):
        raise FileNotFoundError(f"Không tìm thấy cơ sở dữ liệu vector: {args.db}")
    
    # 2. Tải dữ liệu từ tệp PyTorch (.pt)
    # File này chứa một Dictionary gồm: 'embeddings', 'ids', và 'labels'
    blob = torch.load(args.db, weights_only=False)
    emb = blob['embeddings'].numpy() # Chuyển tensor sang mảng NumPy
    ids = blob['ids']                # Danh sách ID sản phẩm
    labels = np.array(blob['labels']) # Nhãn của từng sản phẩm

    # 3. Xác định vị trí (index) của sản phẩm truy vấn trong danh sách
    if args.query_id not in ids:
        raise ValueError(f"ID truy vấn {args.query_id} không tồn tại trong DB")
    
    qi = ids.index(args.query_id)
    
    # 4. Tính toán độ tương đồng Cosine (Cosine Similarity)
    # Hàm này tính toán sự giống nhau giữa vector truy vấn và tất cả các vector khác trong DB
    # Kết quả trả về là một mảng các giá trị từ 0 đến 1
    sims = cosine_similarity(emb)[qi]
    
    # 5. Sắp xếp kết quả
    # np.argsort trả về các chỉ số từ thấp đến cao, ta dùng [::-1] để đảo ngược thành cao đến thấp
    top_idx = np.argsort(sims)[::-1]
    
    # Loại bỏ chính sản phẩm đang truy vấn ra khỏi danh sách kết quả và lấy Top-K
    top_idx = [i for i in top_idx if i != qi][:args.top_k]

    # 6. Hiển thị kết quả ra màn hình
    print(f"Sản phẩm truy vấn: {ids[qi]} (Nhãn={labels[qi]})")
    print("-" * 50)
    for rank, i in enumerate(top_idx, start=1):
        print(f"Hạng {rank}: ID={ids[i]} | Nhãn={labels[i]} | Độ tương đồng={sims[i]:.4f}")


if __name__ == '__main__':
    main()