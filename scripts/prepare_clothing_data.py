"""
Chuẩn bị tập dữ liệu quần áo (clothing dataset) cho việc huấn luyện và dự đoán.
Chuyển đổi file 'images_descriptions.csv' sang định dạng tương thích với luồng xử lý (pipeline) của mô hình.
"""
import pandas as pd
import os
from pathlib import Path

def prepare_clothing_dataset():
    """Chuẩn bị tập dữ liệu quần áo từ file images_descriptions.csv"""
    
    # 1. Định nghĩa các đường dẫn (Paths)
    data_root = Path('/home/tran-dam-quoc-khanh/Documents/CV/data_clothing')
    csv_path = data_root / 'images_descriptions.csv'
    images_path = data_root / 'images_compressed'
    output_csv = data_root / 'images.csv'
    
    print(f"Đang đọc dữ liệu từ {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"Dữ liệu gốc: {len(df)} dòng")
    print(f"Các cột hiện có: {df.columns.tolist()}")
    
    # 2. Kiểm tra các cột bắt buộc phải có
    required_cols = ['image', 'label', 'auto_description']
    for col in required_cols:
        if col not in df.columns:
            print(f"Cảnh báo: Thiếu cột bắt buộc '{col}'")
    
    # Làm sạch dữ liệu: Loại bỏ các dòng bị thiếu tên ảnh hoặc nhãn
    df = df.dropna(subset=['image', 'label'])
    
    # 3. Kiểm tra sự tồn tại thực tế của file ảnh trên ổ đĩa
    def check_image_exists(img_name):
        """Kiểm tra ảnh có tồn tại không, thử cả trường hợp thiếu đuôi .jpg"""
        variants = [img_name]
        if not str(img_name).lower().endswith(('.jpg', '.jpeg', '.png')):
            variants.append(f"{img_name}.jpg")
        
        for variant in variants:
            if (images_path / variant).exists():
                return variant
        return None
    
    print("Đang kiểm tra tệp tin hình ảnh...")
    df['image_file'] = df['image'].apply(check_image_exists)
    missing_images = df['image_file'].isna().sum()
    
    # Loại bỏ các bản ghi không tìm thấy ảnh tương ứng
    if missing_images > 0:
        print(f"Cảnh báo: Không tìm thấy {missing_images} ảnh trong thư mục {images_path}")
        df = df.dropna(subset=['image_file'])
    
    print(f"Số lượng mẫu hợp lệ sau khi lọc: {len(df)}")
    
    # 4. Phân tích phân phối nhãn (Label distribution)
    label_counts = df['label'].value_counts()
    print(f"\nPhân phối nhãn:")
    print(label_counts)
    print(f"\nSố lượng nhãn duy nhất: {df['label'].nunique()}")
    
    # 5. Mã hóa nhãn văn bản thành ID số (Label Encoding)
    # Ví dụ: 'T-shirt' -> 0, 'Jeans' -> 1...
    unique_labels = sorted(df['label'].unique())
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    df['label_id'] = df['label'].map(label_to_id)
    
    # Lưu bảng ánh xạ nhãn để Backend có thể dịch từ ID sang tên loại sản phẩm
    label_mapping = pd.DataFrame({
        'label': unique_labels,
        'label_id': range(len(unique_labels))
    })
    label_mapping_path = data_root / 'label_mapping.csv'
    label_mapping.to_csv(label_mapping_path, index=False)
    print(f"\nĐã lưu bảng ánh xạ nhãn tại {label_mapping_path}")
    
    # 6. Xử lý phần mô tả (Description)
    df['auto_description'] = df['auto_description'].fillna('')
    
    # 7. Tạo DataFrame cuối cùng theo cấu trúc chuẩn của hệ thống
    final_df = pd.DataFrame({
        'productid': df.index,                    # Sử dụng index làm ID sản phẩm tạm thời
        'imageid': df['image'],                   # ID ảnh gốc
        'image_path': df['image_file'],           # Đường dẫn file ảnh chính xác
        'designation': df['auto_description'],    # Tên định danh (lấy từ mô tả tự động)
        'description': df['auto_description'],    # Mô tả chi tiết
        'prdtypecode': df['label_id'],            # ID loại sản phẩm (dạng số)
        'label': df['label'],                     # Tên loại sản phẩm (văn bản)
        'auto_description': df['auto_description']
    })
    
    # Lưu tập dữ liệu đã xử lý
    final_df.to_csv(output_csv, index=False)
    print(f"\nĐã lưu tập dữ liệu đã xử lý tại {output_csv}")
    
    # 8. Hiển thị thống kê tổng quan
    print(f"\nThống kê tập dữ liệu:")
    print(f"- Tổng số mẫu: {len(final_df)}")
    print(f"- Số nhãn duy nhất: {final_df['label'].nunique()}")
    print(f"- Độ dài mô tả trung bình: {final_df['auto_description'].str.len().mean():.1f} ký tự")
    print(f"- Số lượng mô tả trống: {(final_df['auto_description'].str.len() == 0).sum()}")
    
    return final_df, label_to_id

if __name__ == '__main__':
    # Chạy quy trình chuẩn bị
    df, label_mapping = prepare_clothing_dataset()
    print("\nQuá trình chuẩn bị dữ liệu hoàn tất!")
    print(f"Sử dụng file 'data_clothing/images.csv' cho việc huấn luyện và dự đoán.")