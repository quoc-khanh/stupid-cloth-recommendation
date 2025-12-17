#!/usr/bin/env python3
"""
Ingest product data from CSV and embeddings from PyTorch file into PostgreSQL.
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
    p = argparse.ArgumentParser()
    p.add_argument('--db_host', default='localhost')
    p.add_argument('--db_port', default=5432, type=int)
    p.add_argument('--db_name', default='product_recommender')
    p.add_argument('--db_user', default='postgres')
    p.add_argument('--db_password', default='postgres')
    p.add_argument('--data_csv', required=True, help='Merged product CSV with all fields')
    p.add_argument('--embedding_file', required=True, help='Path to embedding_db.pt')
    p.add_argument('--batch_size', default=1000, type=int)
    return p.parse_args()


def create_database_if_not_exists(host, port, user, password, db_name):
    """Create database if it doesn't exist."""
    try:
        conn = psycopg2.connect(host=host, port=port, user=user, password=password, dbname='postgres')
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM pg_database WHERE datname='{db_name}'")
        if not cur.fetchone():
            cur.execute(f"CREATE DATABASE {db_name}")
            print(f"Created database: {db_name}")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Database creation check failed: {e}")


def init_schema(conn, schema_file='database/schema.sql'):
    """Initialize database schema."""
    with open(schema_file, 'r') as f:
        schema_sql = f.read()
    cur = conn.cursor()
    cur.execute(schema_sql)
    conn.commit()
    cur.close()
    print("Schema initialized.")


def ingest_products(conn, df, batch_size=1000):
    """Insert products into the database."""
    cur = conn.cursor()
    
    products = []
    for _, row in df.iterrows():
        products.append((
            str(row['productid']),
            str(row.get('imageid', '')),
            str(row.get('designation', '')),
            str(row.get('description', '')),
            int(row.get('prdtypecode', -1)),
            str(row.get('image_path', ''))
        ))
    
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
    print(f"Inserted {len(products)} products.")


def ingest_embeddings(conn, embedding_file, batch_size=1000):
    """Insert embeddings into the database."""
    blob = torch.load(embedding_file, weights_only=False)
    embeddings = blob['embeddings'].numpy()
    ids = blob['ids']
    
    cur = conn.cursor()
    embedding_data = []
    
    for i, prod_id in enumerate(tqdm(ids, desc="Preparing embeddings")):
        emb_bytes = embeddings[i].tobytes()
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
    print(f"Inserted {len(embedding_data)} embeddings.")


def main():
    args = parse_args()
    
    # Create DB if needed
    create_database_if_not_exists(args.db_host, args.db_port, args.db_user, args.db_password, args.db_name)
    
    # Connect to target database
    conn = psycopg2.connect(
        host=args.db_host,
        port=args.db_port,
        dbname=args.db_name,
        user=args.db_user,
        password=args.db_password
    )
    
    # Initialize schema
    init_schema(conn)
    
    # Load and ingest products
    print(f"Loading product data from {args.data_csv}")
    df = pd.read_csv(args.data_csv)
    ingest_products(conn, df, args.batch_size)
    
    # Ingest embeddings
    print(f"Loading embeddings from {args.embedding_file}")
    ingest_embeddings(conn, args.embedding_file, args.batch_size)
    
    conn.close()
    print("Data ingestion complete!")


if __name__ == '__main__':
    main()
