"""
Lớp quản lý kết nối và các thao tác truy vấn cơ sở dữ liệu PostgreSQL.
Sử dụng Connection Pool để tối ưu hóa hiệu suất và NumPy để xử lý vector embedding.
"""
import psycopg2
from psycopg2.pool import SimpleConnectionPool
import numpy as np
from typing import List, Dict, Optional
import json


class DatabaseManager:
    def __init__(self, host='localhost', port=5432, dbname='product_recommender', 
                 user='postgres', password='postgres', min_conn=1, max_conn=10):
        """
        Khởi tạo bộ kết nối (Connection Pool) tới PostgreSQL.
        :param min_conn: Số lượng kết nối tối thiểu duy trì trong pool.
        :param max_conn: Số lượng kết nối tối đa cho phép.
        """
        self.pool = SimpleConnectionPool(
            min_conn, max_conn,
            host=host, port=port, dbname=dbname, user=user, password=password
        )
    
    def get_conn(self):
        """Lấy một kết nối từ pool."""
        return self.pool.getconn()
    
    def put_conn(self, conn):
        """Trả lại kết nối vào pool sau khi sử dụng xong."""
        self.pool.putconn(conn)
    
    def get_all_embeddings(self) -> tuple:
        """
        Tải toàn bộ vector embeddings từ database để phục vụ tìm kiếm similarity search.
        :return: Một tuple gồm (ma trận numpy embeddings, danh sách product_ids tương ứng).
        """
        conn = self.get_conn()
        cur = conn.cursor()
        # Lấy product_id và dữ liệu nhị phân của embedding
        cur.execute("SELECT product_id, embedding, embedding_dim FROM embeddings ORDER BY id")
        rows = cur.fetchall()
        cur.close()
        self.put_conn(conn)
        
        # Tách IDs
        ids = [row[0] for row in rows]
        
        # Chuyển đổi dữ liệu binary (buffer) từ Postgres sang mảng NumPy float32
        embeddings = np.array([
            np.frombuffer(row[1], dtype=np.float32).reshape(-1) for row in rows
        ])
        return embeddings, ids
    
    def get_product_by_id(self, product_id: str) -> Optional[Dict]:
        """
        Lấy thông tin chi tiết (metadata) của một sản phẩm dựa trên ID.
        :param product_id: ID của sản phẩm cần tìm.
        :return: Dictionary chứa thông tin sản phẩm hoặc None nếu không thấy.
        """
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
        """
        Lấy thông tin của nhiều sản phẩm cùng lúc dựa trên danh sách IDs.
        Thường dùng để hiển thị kết quả sau khi đã tìm được các sản phẩm tương đồng nhất.
        """
        if not product_ids:
            return []
            
        conn = self.get_conn()
        cur = conn.cursor()
        # Tạo placeholder động cho câu lệnh IN (%s, %s, ...)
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
        """
        Lưu vết (Log) các truy vấn của người dùng vào database để phục vụ phân tích.
        :param results: Danh sách kết quả trả về (được lưu dưới dạng JSON).
        :param query_time: Thời gian thực hiện truy vấn (giây).
        """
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
        """Đóng tất cả các kết nối trong pool khi ứng dụng dừng."""
        self.pool.closeall()