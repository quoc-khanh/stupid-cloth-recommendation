#!/usr/bin/env python3
"""
Script hợp nhất dữ liệu huấn luyện (train) và dữ liệu kiểm thử (test) thành một file CSV duy nhất.
Mục đích: Chuẩn bị một danh mục sản phẩm tổng thể để nạp vào Database/Hệ thống tìm kiếm.
"""
import pandas as pd
import os


def merge_datasets(x_train, y_train, x_test, output_file):
    """
    Hợp nhất các tập dữ liệu huấn luyện và kiểm thử.
    :param x_train: File CSV chứa thông tin sản phẩm (Train)
    :param y_train: File CSV chứa nhãn/loại sản phẩm (Train)
    :param x_test: File CSV chứa thông tin sản phẩm (Test)
    :param output_file: Đường dẫn lưu file CSV sau khi hợp nhất
    """
    # 1. Xử lý dữ liệu Huấn luyện (Train)
    print("Đang đọc dữ liệu Train...")
    df_train = pd.read_csv(x_train)
    df_y = pd.read_csv(y_train)
    # Gán nhãn (prdtypecode) từ file Y vào file X dựa trên thứ tự dòng
    df_train['prdtypecode'] = df_y['prdtypecode']
    
    # 2. Xử lý dữ liệu Kiểm thử (Test)
    print("Đang đọc dữ liệu Test...")
    df_test = pd.read_csv(x_test)
    # Vì dữ liệu Test thường không có nhãn công khai, ta gán tạm giá trị -1
    df_test['prdtypecode'] = -1  
    
    # 3. Hợp nhất (Concatenate) hai tập dữ liệu theo chiều dọc
    print("Đang hợp nhất danh sách...")
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    
    # 4. Tạo tên file ảnh (image_path) theo định dạng chuẩn của bộ dữ liệu
    # Ví dụ: image_123_product_456.jpg
    df_all['productid'] = df_all['productid'].astype(str)
    df_all['imageid'] = df_all['imageid'].astype(str)
    df_all['image_path'] = 'image_' + df_all['imageid'] + '_product_' + df_all['productid'] + '.jpg'
    
    # 5. Xử lý dữ liệu thiếu (NaN)
    # Thay thế các giá trị trống bằng chuỗi rỗng để tránh lỗi khi nạp vào DB hoặc xử lý văn bản
    df_all['designation'] = df_all['designation'].fillna('')
    df_all['description'] = df_all['description'].fillna('')
    
    # 6. Xuất kết quả ra file CSV
    df_all.to_csv(output_file, index=False)
    print(f"Hoàn thành! Đã hợp nhất {len(df_all)} sản phẩm vào file: {output_file}")


if __name__ == '__main__':
    # Cấu hình đường dẫn thư mục chứa dữ liệu
    DATA_ROOT = 'data'
    
    # Kiểm tra sự tồn tại của thư mục data trước khi chạy
    if not os.path.exists(DATA_ROOT):
        print(f"Lỗi: Thư mục {DATA_ROOT} không tồn tại.")
    else:
        merge_datasets(
            x_train=os.path.join(DATA_ROOT, 'X_train_update.csv'),
            y_train=os.path.join(DATA_ROOT, 'Y_train_CVw08PX.csv'),
            x_test=os.path.join(DATA_ROOT, 'X_test_update.csv'),
            output_file=os.path.join(DATA_ROOT, 'all_products.csv')
        )