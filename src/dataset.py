"""
Multimodal dataset and preprocessing utilities.
Derived from notebook `cv-final-1.ipynb`.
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
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def build_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)


def create_final_dataframe(x_file: str, y_file: str | None = None, image_folder: str | None = None, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Read, merge labels, sample, build image paths, and filter samples without images.
    For clothing dataset: expects columns [image, label, auto_description]
    """
    df_x = pd.read_csv(x_file)

    # For clothing dataset with label column - keep prdtypecode if it exists (numeric)
    if 'prdtypecode' not in df_x.columns or df_x['prdtypecode'].isna().all():
        if 'label' in df_x.columns:
            # Map string labels to integers if needed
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
    
    # Ensure prdtypecode is integer
    df_x['prdtypecode'] = df_x['prdtypecode'].astype(int)

    if 0 < sample_frac < 1.0:
        df_x = df_x.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
        print(f"Sampled {sample_frac*100}% data: {len(df_x)} rows.")

    # Handle both old e-commerce format and new clothing format
    # Check if image_path already exists (pre-processed clothing dataset)
    if 'image_path' in df_x.columns and 'productid' in df_x.columns:
        # Already processed clothing dataset from images.csv
        df_x['productid'] = df_x['productid'].astype(str)
        df_x['imageid'] = df_x['imageid'].astype(str)
        df_x['designation'] = df_x['designation'].fillna('')
        df_x['description'] = df_x['description'].fillna('')
    elif 'productid' in df_x.columns:
        # Old e-commerce format
        df_x['productid'] = df_x['productid'].astype(str)
        df_x['imageid'] = df_x['imageid'].astype(str)
        df_x['image_path'] = 'image_' + df_x['imageid'] + '_product_' + df_x['productid'] + '.jpg'
        df_x['designation'] = df_x['designation'].fillna('')
        df_x['description'] = df_x['description'].fillna('')
    else:
        # Clothing dataset: image column contains filename (may need .jpg)
        if 'image' in df_x.columns:
            df_x['productid'] = df_x.index.astype(str)
            df_x['imageid'] = df_x['image'].astype(str)
            # Add .jpg if not present
            df_x['image_path'] = df_x['image'].apply(
                lambda x: x if str(x).lower().endswith(('.jpg', '.jpeg', '.png')) else f"{x}.jpg"
            )
            df_x['designation'] = df_x.get('auto_description', '').fillna('')
            df_x['description'] = df_x.get('auto_description', '').fillna('')

    if image_folder and os.path.exists(image_folder):
        df_x['full_image_path'] = df_x['image_path'].apply(lambda x: os.path.join(image_folder, x))
        df_final = df_x[df_x['full_image_path'].apply(os.path.exists)].reset_index(drop=True)
    else:
        df_final = df_x.copy()

    print(f"Processed {os.path.basename(x_file)} - valid samples with images: {len(df_final)}")
    return df_final


class MultimodalProductDataset(Dataset):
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

        img_path = row['full_image_path']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image = self.transform(image)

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
    image_transform = build_transforms(image_size)
    tokenizer = build_tokenizer(bert_model_name)

    print("Sampling 20% of Train and merging labels...")
    train_df = create_final_dataframe(x_file=x_train_file, y_file=y_train_file, image_folder=image_train_folder, sample_frac=train_sample_frac)
    test_df = create_final_dataframe(x_file=x_test_file, y_file=None, image_folder=image_test_folder, sample_frac=1.0)

    train_dataset = MultimodalProductDataset(train_df, image_transform, tokenizer, max_length, image_size)
    test_dataset = MultimodalProductDataset(test_df, image_transform, tokenizer, max_length, image_size)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    all_data = pd.concat([train_df, test_df], ignore_index=True)
    all_dataset = MultimodalProductDataset(all_data, image_transform, tokenizer, max_length, image_size)
    all_dataloader = DataLoader(all_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Total samples for DB (sampled Train + full Test): {len(all_dataset)}")
    return train_dataloader, test_dataloader, all_dataloader, all_data
