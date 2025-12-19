#!/usr/bin/env python3
"""
Script nạp dữ liệu sản phẩm từ file CSV và vector embeddings từ file PyTorch vào PostgreSQL.
Hỗ trợ cơ chế 'ON CONFLICT' để tránh trùng lặp dữ liệu và cập nhật dữ liệu mới.
"""
import os
import argparse
import psycopg2
from psycopg2.extras import execute_batch
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm


def parse_args():
    """Thiết lập các tham số dòng lệnh để linh hoạt cấu hình DB và đường dẫn file."""
    p = argparse.ArgumentParser()
    p.add_argument('--db_host', default='localhost')
    p.add_argument('--db_port', default=5432, type=int)
    p.add_argument('--db_name', default='product_recommender')
    p.add_argument('--db_user', default='postgres')
    p.add_argument('--db_password', default='postgres')
    p.add_argument('--data_csv', required=True, help='File CSV chứa thông tin chi tiết sản phẩm')
    p.add_argument('--embedding_file', required=True, help='Đường dẫn tới file embedding_db.pt')
    p.add_argument('--batch_size', default=1000, type=int, help='Số lượng bản ghi mỗi lần insert để tối ưu hiệu suất')
    return p.parse_args()


def create_database_if_not_exists(host, port, user, password, db_name):
    """
    Tự động kiểm tra và tạo database nếu chưa tồn tại.
    Kết nối tới database mặc định 'postgres' để thực hiện lệnh CREATE DATABASE.
    """
    try:
        conn = psycopg2.connect(host=host, port=port, user=user, password=password, dbname='postgres')
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM pg_database WHERE datname='{db_name}'")
        if not cur.fetchone():
            cur.execute(f"CREATE DATABASE {db_name}")
            print(f"Đã tạo database mới: {db_name}")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Lỗi khi kiểm tra/tạo database: {e}")


def init_schema(conn, schema_file='database/schema.sql'):
    """
    Đọc file schema.sql để khởi tạo cấu trúc các bảng (products, embeddings, logs).
    """
    if not os.path.exists(schema_file):
        print(f"Cảnh báo: Không tìm thấy file schema {schema_file}")
        return
        
    with open(schema_file, 'r') as f:
        schema_sql = f.read()
    cur = conn.cursor()
    cur.execute(schema_sql)
    conn.commit()
    cur.close()
    print("Đã khởi tạo cấu trúc bảng (Schema).")


def ingest_products(conn, df, batch_size=1000):
    """
    Nạp thông tin metadata của sản phẩm vào bảng 'products'.
    Sử dụng execute_batch để tăng tốc độ nạp hàng nghìn bản ghi cùng lúc.
    """
    cur = conn.cursor()
    
    products = []
    for _, row in df.iterrows():
        # Chuẩn bị dữ liệu theo đúng thứ tự cột trong DB
        products.append((
            str(row['productid']),
            str(row.get('imageid', '')),
            str(row.get('designation', '')),
            str(row.get('description', '')),
            int(row.get('prdtypecode', -1)),
            str(row.get('image_path', ''))
        ))
    
    # Câu lệnh SQL hỗ trợ Upsert (Insert hoặc Update nếu đã tồn tại product_id)
    insert_query = """
        INSERT INTO products (product_id, image_id, designation, description, product_type_code, image_path)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (product_id) DO UPDATE SET
            image_id = EXCLUDED.image_id,
            designation = EXCLUDED.designation,
            description = EXCLUDED.description,
            product_type_code = EXCLUDED.product_type_code,
            image_path = EXCLUDED.image_path,
            updated_at = CURRENT_TIMESTAMP
    """
    
    execute_batch(cur, insert_query, products, page_size=batch_size)
    conn.commit()
    cur.close()
    print(f"Đã nạp {len(products)} sản phẩm vào database.")


def ingest_embeddings(conn, embedding_file, batch_size=1000):
    """
    Nạp vector embeddings vào bảng 'embeddings'.
    Dữ liệu vector được chuyển từ mảng NumPy sang dạng nhị phân (bytes) để lưu vào cột BYTEA.
    """
    # Tải file PyTorch chứa dict {'embeddings': Tensor, 'ids': List}
    blob = torch.load(embedding_file, weights_only=False)
    embeddings = blob['embeddings'].numpy()
    ids = blob['ids']
    
    cur = conn.cursor()
    embedding_data = []
    
    # Duyệt qua từng vector và ID tương ứng
    for i, prod_id in enumerate(tqdm(ids, desc="Đang chuẩn bị dữ liệu vector")):
        emb_bytes = embeddings[i].tobytes() # Chuyển vector thành chuỗi byte
        embedding_data.append((str(prod_id), emb_bytes, int(embeddings.shape[1])))
    
    insert_query = """
        INSERT INTO embeddings (product_id, embedding, embedding_dim)
        VALUES (%s, %s, %s)
        ON CONFLICT (product_id) DO UPDATE SET
            embedding = EXCLUDED.embedding,
            embedding_dim = EXCLUDED.embedding_dim,
            created_at = CURRENT_TIMESTAMP
    """
    
    execute_batch(cur, insert_query, embedding_data, page_size=batch_size)
    conn.commit()
    cur.close()
    print(f"Đã nạp {len(embedding_data)} vector embeddings vào database.")


def main():
    """Luồng xử lý chính của script."""
    args = parse_args()
    
    # 1. Đảm bảo Database tồn tại
    create_database_if_not_exists(args.db_host, args.db_port, args.db_user, args.db_password, args.db_name)
    
    # 2. Kết nối tới database mục tiêu
    conn = psycopg2.connect(
        host=args.db_host,
        port=args.db_port,
        dbname=args.db_name,
        user=args.db_user,
        password=args.db_password
    )
    
    # 3. Tạo bảng (nếu chưa có)
    init_schema(conn)
    
    # 4. Đọc CSV và nạp metadata
    print(f"Đang đọc dữ liệu sản phẩm từ {args.data_csv}...")
    df = pd.read_csv(args.data_csv)
    ingest_products(conn, df, args.batch_size)
    
    # 5. Đọc file .pt và nạp vector
    print(f"Đang nạp vector từ {args.embedding_file}...")
    ingest_embeddings(conn, args.embedding_file, args.batch_size)
    
    conn.close()
    print("Hoàn thành quá trình nạp dữ liệu!")


if __name__ == '__main__':
    main()