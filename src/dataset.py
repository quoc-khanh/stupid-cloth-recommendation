"""
Tiện ích quản lý tập dữ liệu đa phương thức (Multimodal) và tiền xử lý.
Module này chuyển đổi dữ liệu thô từ CSV và hình ảnh thành các Tensor sẵn sàng cho huấn luyện AI.
"""
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer


def build_transforms(image_size: int):
    """
    Xây dựng quy trình biến đổi hình ảnh:
    1. Resize về kích thước chuẩn (thường là 224x224).
    2. Chuyển sang Tensor.
    3. Chuẩn hóa theo thông số của ImageNet (mean/std).
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def build_tokenizer(model_name: str):
    """Khởi tạo bộ tách từ (Tokenizer) từ HuggingFace cho các mô hình như BERT."""
    return AutoTokenizer.from_pretrained(model_name)


def create_final_dataframe(x_file: str, y_file: str | None = None, image_folder: str | None = None, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Đọc CSV, gộp nhãn, xây dựng đường dẫn ảnh và lọc các mẫu không có tệp ảnh thực tế.
    Hỗ trợ cả định dạng cũ (Rakuten) và định dạng mới (Clothing).
    """
    df_x = pd.read_csv(x_file)

    # 1. Xử lý nhãn (Label): Chuyển nhãn văn bản thành số nguyên (prdtypecode)
    if 'prdtypecode' not in df_x.columns or df_x['prdtypecode'].isna().all():
        if 'label' in df_x.columns:
            if df_x['label'].dtype == object:
                unique_labels = sorted(df_x['label'].unique())
                label_map = {label: idx for idx, label in enumerate(unique_labels)}
                df_x['prdtypecode'] = df_x['label'].map(label_map)
            else:
                df_x['prdtypecode'] = df_x['label']
        elif y_file and os.path.exists(y_file):
            df_y = pd.read_csv(y_file)
            df_x['prdtypecode'] = df_y['prdtypecode']
        else:
            df_x['prdtypecode'] = -1
    
    df_x['prdtypecode'] = df_x['prdtypecode'].astype(int)

    # 2. Lấy mẫu dữ liệu (Sampling) nếu cần thiết để giảm thời gian huấn luyện
    if 0 < sample_frac < 1.0:
        df_x = df_x.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
        print(f"Đã lấy mẫu {sample_frac*100}% dữ liệu: {len(df_x)} dòng.")

    # 3. Xây dựng đường dẫn hình ảnh (Image Path)
    if 'image_path' in df_x.columns and 'productid' in df_x.columns:
        # Trường hợp dữ liệu quần áo đã qua xử lý
        df_x['productid'] = df_x['productid'].astype(str)
        df_x['imageid'] = df_x['imageid'].astype(str)
    elif 'productid' in df_x.columns:
        # Trường hợp bộ dữ liệu Rakuten gốc
        df_x['productid'] = df_x['productid'].astype(str)
        df_x['imageid'] = df_x['imageid'].astype(str)
        df_x['image_path'] = 'image_' + df_x['imageid'] + '_product_' + df_x['productid'] + '.jpg'
    else:
        # Trường hợp bộ dữ liệu quần áo thô
        if 'image' in df_x.columns:
            df_x['productid'] = df_x.index.astype(str)
            df_x['imageid'] = df_x['image'].astype(str)
            df_x['image_path'] = df_x['image'].apply(
                lambda x: x if str(x).lower().endswith(('.jpg', '.jpeg', '.png')) else f"{x}.jpg"
            )

    df_x['designation'] = df_x.get('designation', df_x.get('auto_description', '')).fillna('')
    df_x['description'] = df_x.get('description', df_x.get('auto_description', '')).fillna('')

    # 4. Kiểm tra sự tồn tại của file ảnh trên ổ đĩa
    if image_folder and os.path.exists(image_folder):
        df_x['full_image_path'] = df_x['image_path'].apply(lambda x: os.path.join(image_folder, x))
        # Chỉ giữ lại những dòng có file ảnh thực tế
        df_final = df_x[df_x['full_image_path'].apply(os.path.exists)].reset_index(drop=True)
    else:
        df_final = df_x.copy()

    print(f"Xử lý {os.path.basename(x_file)} - Mẫu hợp lệ: {len(df_final)}")
    return df_final


class MultimodalProductDataset(Dataset):
    """
    Lớp Dataset tùy chỉnh của PyTorch để nạp song song Ảnh và Văn bản.
    """
    def __init__(self, data_frame: pd.DataFrame, image_transform, tokenizer, max_length: int, image_size: int):
        self.data = data_frame
        self.transform = image_transform
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Xử lý hình ảnh
        img_path = row['full_image_path']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Nếu ảnh lỗi, trả về một ảnh đen để không làm dừng quá trình huấn luyện
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image = self.transform(image)

        # Xử lý văn bản (Kết hợp Designation và Description)
        text_input = str(row['designation']) + " " + str(row['description'])
        encoded_text = self.tokenizer(
            text_input,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'product_id': row['productid'],
            'image': image,
            'input_ids': encoded_text['input_ids'].squeeze(0),
            'attention_mask': encoded_text['attention_mask'].squeeze(0),
            'label': torch.tensor(row['prdtypecode'], dtype=torch.long)
        }


def get_dataloaders(
    x_train_file: str,
    y_train_file: str,
    x_test_file: str,
    image_train_folder: str,
    image_test_folder: str,
    batch_size: int,
    image_size: int,
    max_length: int,
    bert_model_name: str,
    train_sample_frac: float = 0.2
):
    """
    Hàm tiện ích để tạo nhanh các DataLoader cho việc huấn luyện, kiểm thử và nạp DB.
    """
    image_transform = build_transforms(image_size)
    tokenizer = build_tokenizer(bert_model_name)

    # Tạo DataFrame cho Train và Test
    train_df = create_final_dataframe(x_file=x_train_file, y_file=y_train_file, image_folder=image_train_folder, sample_frac=train_sample_frac)
    test_df = create_final_dataframe(x_file=x_test_file, y_file=None, image_folder=image_test_folder, sample_frac=1.0)

    # Khởi tạo Datasets
    train_dataset = MultimodalProductDataset(train_df, image_transform, tokenizer, max_length, image_size)
    test_dataset = MultimodalProductDataset(test_df, image_transform, tokenizer, max_length, image_size)

    # Khởi tạo DataLoaders
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # Tạo thêm một Loader chứa toàn bộ dữ liệu để trích xuất embeddings nạp vào Database
    all_data = pd.concat([train_df, test_df], ignore_index=True)
    all_dataset = MultimodalProductDataset(all_data, image_transform, tokenizer, max_length, image_size)
    all_dataloader = DataLoader(all_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Tổng số mẫu để nạp DB: {len(all_dataset)}")
    return train_dataloader, test_dataloader, all_dataloader, all_data