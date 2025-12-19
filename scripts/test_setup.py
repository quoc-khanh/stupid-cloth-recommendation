#!/usr/bin/env python3
"""
Script kiểm tra toàn diện cấu hình triển khai (Production Setup).
Đảm bảo tất cả các thành phần: Mã nguồn, Dữ liệu, Frontend và Docker đã sẵn sàng trước khi khởi chạy.
"""
import os
import sys


def test_imports():
    """
    Kiểm tra khả năng nạp (import) của tất cả các module quan trọng.
    Nếu bước này lỗi, có thể do thiếu thư viện trong requirements.txt hoặc sai cấu trúc thư mục.
    """
    print("Đang kiểm tra các module hệ thống...")
    try:
        # Kiểm tra core logic
        from src import dataset, model, training
        # Kiểm tra backend services
        from backend import database, inference
        print("✅ Tất cả các module đã được nạp thành công")
        return True
    except Exception as e:
        print(f"❌ Lỗi nạp module: {e}")
        return False


def test_data_files():
    """
    Kiểm tra sự tồn tại của các tệp dữ liệu đầu vào và các tệp artifacts (kết quả huấn luyện).
    Đây là điều kiện cần để API có thể truy vấn và gợi ý sản phẩm.
    """
    print("\nĐang kiểm tra các tệp dữ liệu...")
    required = [
        'data/X_train_update.csv',     # Dữ liệu thuộc tính sản phẩm (Train)
        'data/Y_train_CVw08PX.csv',    # Nhãn sản phẩm (Train)
        'data/X_test_update.csv',      # Dữ liệu thuộc tính sản phẩm (Test)
        'artifacts/embedding_db.pt'    # Tệp vector embedding cực kỳ quan trọng
    ]
    
    all_exist = True
    for f in required:
        exists = os.path.exists(f)
        status = "✅" if exists else "❌"
        print(f"{status} {f}")
        if not exists:
            all_exist = False
    
    return all_exist


def test_frontend():
    """
    Kiểm tra các tệp giao diện và cấu hình hạ tầng (Docker/SQL).
    Đảm bảo phần hiển thị cho người dùng và cấu hình môi trường đã sẵn sàng.
    """
    print("\nĐang kiểm tra tệp Frontend và cấu hình hạ tầng...")
    frontend_files = [
        'frontend/index.html',         # Trang chủ giao diện người dùng
        'database/schema.sql',         # Cấu trúc bảng cơ sở dữ liệu
        'docker-compose.yml'           # Cấu hình container (FastAPI + Postgres)
    ]
    
    all_exist = True
    for f in frontend_files:
        exists = os.path.exists(f)
        status = "✅" if exists else "❌"
        print(f"{status} {f}")
        if not exists:
            all_exist = False
    
    return all_exist


def main():
    """Luồng xử lý chính: Chạy tất cả các bài kiểm tra và tóm tắt kết quả."""
    print("=" * 60)
    print("KIỂM TRA THIẾT LẬP TRIỂN KHAI (PRODUCTION TEST)")
    print("=" * 60)
    
    results = []
    # Thực hiện các bài test
    results.append(("Nạp Module (Imports)", test_imports()))
    results.append(("Tệp dữ liệu (Data Files)", test_data_files()))
    results.append(("Tệp giao diện/Docker (Frontend)", test_frontend()))
    
    print("\n" + "=" * 60)
    print("TỔNG KẾT KIỂM TRA")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ ĐẠT" if passed else "❌ LỖI"
        print(f"{status}: {name}")
    
    all_passed = all(r[1] for r in results)
    
    # 5. Hướng dẫn các bước tiếp theo nếu mọi thứ đã sẵn sàng
    if all_passed:
        print("\n✅ Chúc mừng! Tất cả bài kiểm tra đã vượt qua. Hệ thống sẵn sàng triển khai.")
        
        
        
        print("\nCÁC BƯỚC TIẾP THEO ĐỂ KHỞI CHẠY:")
        print("1. Hợp nhất dữ liệu:     python scripts/merge_data.py")
        print("2. Khởi chạy Docker:    docker-compose up -d")
        print("3. Nạp dữ liệu vào DB:  python database/ingest_data.py --data_csv data/all_products.csv --embedding_file artifacts/embedding_db.pt")
        print("4. Truy cập giao diện:  Mở http://localhost:3000")
        return 0
    else:
        print("\n❌ Một số bài kiểm tra thất bại. Vui lòng kiểm tra lại các mục báo đỏ ở trên.")
        return 1


if __name__ == '__main__':
    # Thoát chương trình với mã trạng thái (0 nếu thành công, 1 nếu lỗi)
    sys.exit(main())