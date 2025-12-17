"""
Prepare clothing dataset for training and inference.
Converts images_descriptions.csv to format compatible with training pipeline.
"""
import pandas as pd
import os
from pathlib import Path

def prepare_clothing_dataset():
    """Prepare clothing dataset from images_descriptions.csv"""
    
    # Paths
    data_root = Path('/home/tran-dam-quoc-khanh/Documents/CV/data_clothing')
    csv_path = data_root / 'images_descriptions.csv'
    images_path = data_root / 'images_compressed'
    output_csv = data_root / 'images.csv'
    
    print(f"Reading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"Original dataset: {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check for required columns
    required_cols = ['image', 'label', 'auto_description']
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Missing column '{col}'")
    
    # Clean and validate data
    df = df.dropna(subset=['image', 'label'])
    
    # Ensure image files exist
    def check_image_exists(img_name):
        # Try with and without .jpg extension
        variants = [img_name]
        if not str(img_name).lower().endswith(('.jpg', '.jpeg', '.png')):
            variants.append(f"{img_name}.jpg")
        
        for variant in variants:
            if (images_path / variant).exists():
                return variant
        return None
    
    df['image_file'] = df['image'].apply(check_image_exists)
    missing_images = df['image_file'].isna().sum()
    
    if missing_images > 0:
        print(f"Warning: {missing_images} images not found in {images_path}")
        df = df.dropna(subset=['image_file'])
    
    print(f"Valid samples after filtering: {len(df)}")
    
    # Get label statistics
    label_counts = df['label'].value_counts()
    print(f"\nLabel distribution:")
    print(label_counts)
    print(f"\nNumber of unique labels: {df['label'].nunique()}")
    
    # Create label encoding
    unique_labels = sorted(df['label'].unique())
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    df['label_id'] = df['label'].map(label_to_id)
    
    # Save label mapping
    label_mapping = pd.DataFrame({
        'label': unique_labels,
        'label_id': range(len(unique_labels))
    })
    label_mapping_path = data_root / 'label_mapping.csv'
    label_mapping.to_csv(label_mapping_path, index=False)
    print(f"\nSaved label mapping to {label_mapping_path}")
    
    # Fill missing descriptions
    df['auto_description'] = df['auto_description'].fillna('')
    
    # Create final dataset
    final_df = pd.DataFrame({
        'productid': df.index,
        'imageid': df['image'],
        'image_path': df['image_file'],
        'designation': df['auto_description'],
        'description': df['auto_description'],
        'prdtypecode': df['label_id'],
        'label': df['label'],
        'auto_description': df['auto_description']
    })
    
    # Save processed dataset
    final_df.to_csv(output_csv, index=False)
    print(f"\nSaved processed dataset to {output_csv}")
    print(f"Total products: {len(final_df)}")
    
    # Statistics
    print(f"\nDataset statistics:")
    print(f"- Total samples: {len(final_df)}")
    print(f"- Unique labels: {final_df['label'].nunique()}")
    print(f"- Samples per label (top 10):")
    print(final_df['label'].value_counts().head(10))
    print(f"\n- Description lengths (mean): {final_df['auto_description'].str.len().mean():.1f} chars")
    print(f"- Empty descriptions: {(final_df['auto_description'].str.len() == 0).sum()}")
    
    return final_df, label_to_id

if __name__ == '__main__':
    df, label_mapping = prepare_clothing_dataset()
    print("\nDataset preparation complete!")
    print(f"Use 'data_clothing/images.csv' for training and inference.")
