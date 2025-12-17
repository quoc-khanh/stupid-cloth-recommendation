"""
Database connection and operations.
"""
import psycopg2
from psycopg2.pool import SimpleConnectionPool
import numpy as np
from typing import List, Dict, Optional
import json


class DatabaseManager:
    def __init__(self, host='localhost', port=5432, dbname='product_recommender', 
                 user='postgres', password='postgres', min_conn=1, max_conn=10):
        self.pool = SimpleConnectionPool(
            min_conn, max_conn,
            host=host, port=port, dbname=dbname, user=user, password=password
        )
    
    def get_conn(self):
        return self.pool.getconn()
    
    def put_conn(self, conn):
        self.pool.putconn(conn)
    
    def get_all_embeddings(self) -> tuple:
        """Load all embeddings from database."""
        conn = self.get_conn()
        cur = conn.cursor()
        cur.execute("SELECT product_id, embedding, embedding_dim FROM embeddings ORDER BY id")
        rows = cur.fetchall()
        cur.close()
        self.put_conn(conn)
        
        ids = [row[0] for row in rows]
        dim = rows[0][2] if rows else 512
        embeddings = np.array([
            np.frombuffer(row[1], dtype=np.float32).reshape(-1) for row in rows
        ])
        return embeddings, ids
    
    def get_product_by_id(self, product_id: str) -> Optional[Dict]:
        """Fetch product metadata."""
        conn = self.get_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT product_id, image_id, designation, description, 
                   product_type_code, image_path 
            FROM products WHERE product_id = %s
        """, (product_id,))
        row = cur.fetchone()
        cur.close()
        self.put_conn(conn)
        
        if row:
            return {
                'product_id': row[0],
                'image_id': row[1],
                'designation': row[2],
                'description': row[3],
                'product_type_code': row[4],
                'image_path': row[5]
            }
        return None
    
    def get_products_by_ids(self, product_ids: List[str]) -> List[Dict]:
        """Fetch multiple products."""
        conn = self.get_conn()
        cur = conn.cursor()
        placeholders = ','.join(['%s'] * len(product_ids))
        cur.execute(f"""
            SELECT product_id, image_id, designation, description, 
                   product_type_code, image_path 
            FROM products WHERE product_id IN ({placeholders})
        """, tuple(product_ids))
        rows = cur.fetchall()
        cur.close()
        self.put_conn(conn)
        
        return [{
            'product_id': r[0],
            'image_id': r[1],
            'designation': r[2],
            'description': r[3],
            'product_type_code': r[4],
            'image_path': r[5]
        } for r in rows]
    
    def log_query(self, query_text: str, query_image_path: str, 
                  top_k: int, results: List[Dict], query_time: float):
        """Log a query for analytics."""
        conn = self.get_conn()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO query_logs (query_text, query_image_path, top_k, results, query_time)
            VALUES (%s, %s, %s, %s, %s)
        """, (query_text, query_image_path, top_k, json.dumps(results), query_time))
        conn.commit()
        cur.close()
        self.put_conn(conn)
    
    def close(self):
        self.pool.closeall()
