#!/usr/bin/env python3
"""
Merge train and test data into a single CSV for database ingestion.
"""
import pandas as pd
import os


def merge_datasets(x_train, y_train, x_test, output_file):
    """Merge training and test datasets."""
    # Load train data
    df_train = pd.read_csv(x_train)
    df_y = pd.read_csv(y_train)
    df_train['prdtypecode'] = df_y['prdtypecode']
    
    # Load test data
    df_test = pd.read_csv(x_test)
    df_test['prdtypecode'] = -1  # Test has no labels
    
    # Merge
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    
    # Add image path
    df_all['productid'] = df_all['productid'].astype(str)
    df_all['imageid'] = df_all['imageid'].astype(str)
    df_all['image_path'] = 'image_' + df_all['imageid'] + '_product_' + df_all['productid'] + '.jpg'
    
    # Fill NaN
    df_all['designation'] = df_all['designation'].fillna('')
    df_all['description'] = df_all['description'].fillna('')
    
    # Save
    df_all.to_csv(output_file, index=False)
    print(f"Merged {len(df_all)} products to {output_file}")


if __name__ == '__main__':
    DATA_ROOT = 'data'
    merge_datasets(
        x_train=os.path.join(DATA_ROOT, 'X_train_update.csv'),
        y_train=os.path.join(DATA_ROOT, 'Y_train_CVw08PX.csv'),
        x_test=os.path.join(DATA_ROOT, 'X_test_update.csv'),
        output_file=os.path.join(DATA_ROOT, 'all_products.csv')
    )
