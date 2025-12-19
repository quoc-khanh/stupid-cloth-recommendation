"""
Hệ thống FastAPI Backend cho dịch vụ gợi ý sản phẩm.
Hỗ trợ cả việc đọc dữ liệu từ Database (PostgreSQL) hoặc từ File (CSV/PT) để đảm bảo tính linh hoạt.
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import os
import time
import shutil
from typing import Optional
from pydantic import BaseModel
from backend.database import DatabaseManager
from backend.inference import InferenceService


app = FastAPI(title="Product Recommender API", version="1.0.0")

# 1. Cấu hình CORS: Cho phép các ứng dụng Frontend (React, Vue, v.v.) gọi API từ các domain khác
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thư mục lưu trữ ảnh người dùng tải lên để truy vấn
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 2. Cấu hình kết nối Cơ sở dữ liệu
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', 5432)),
    'dbname': os.getenv('DB_NAME', 'product_recommender'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

# Khởi tạo các biến toàn cục để làm bộ nhớ đệm (Cache)
db_manager = None
inference_service = InferenceService()
embeddings_cache = None
ids_cache = None
product_data = None
labels_cache = None
texts_cache = None
has_description_cache = None


@app.on_event("startup")
async def startup_event():
    """
    Sự kiện chạy khi server bắt đầu: Tải dữ liệu vào bộ nhớ để tăng tốc độ truy vấn.
    """
    global embeddings_cache, ids_cache, db_manager, product_data, labels_cache, texts_cache, has_description_cache, inference_service
    print("Đang tải dữ liệu embeddings...")
    
    # Ưu tiên tải từ file .pt nếu không có DB hoặc cấu hình chạy file
    embedding_file = os.getenv('EMBEDDING_FILE', 'artifacts/embedding_db.pt')
    if os.path.exists(embedding_file):
        import torch
        import pandas as pd
        import numpy as np
        blob = torch.load(embedding_file, weights_only=False)
        embeddings_cache = blob['embeddings'].numpy()
        ids_cache = blob['ids']
        print(f"Đã tải {len(ids_cache)} vector từ file.")
        
        # Tải metadata sản phẩm từ CSV để hiển thị thông tin khi tìm thấy
        csv_file = os.getenv('PRODUCT_CSV', 'data/all_products.csv')
        if os.path.exists(csv_file):
            product_data = pd.read_csv(csv_file)
            print(f"Đã tải {len(product_data)} dòng metadata từ CSV.")
            
            # Chuẩn bị dữ liệu cho quy trình Reranking (phân loại + mô tả văn bản)
            if 'label' in product_data.columns:
                labels_cache = product_data['prdtypecode'].values  
                texts_cache = product_data['auto_description'].fillna('').values
                
                # Đánh dấu item nào có mô tả (không rỗng và không phải NaN)
                has_description_cache = (product_data['auto_description'].notna() & 
                                       (product_data['auto_description'] != '')).values
                items_with_desc = has_description_cache.sum()
                print(f"Phát hiện {items_with_desc}/{len(product_data)} sản phẩm có mô tả.")
                
                num_classes = len(product_data['prdtypecode'].unique())
                model_weights = os.getenv('MODEL_WEIGHTS', 'artifacts/model_weights.pt')
                inference_service = InferenceService(
                    model_path=model_weights if os.path.exists(model_weights) else None,
                    num_classes=num_classes
                )
                print(f"Khởi tạo Inference với {num_classes} lớp sản phẩm.")
    
    # Thử kết nối tới Database PostgreSQL
    try:
        db_manager = DatabaseManager(**DB_CONFIG)
        print("Kết nối Database thành công.")
    except Exception as e:
        print(f"Database không khả dụng, chuyển sang chế độ sử dụng File: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Đóng các kết nối khi server tắt."""
    if db_manager:
        db_manager.close()


class RecommendationResponse(BaseModel):
    """Định nghĩa cấu trúc dữ liệu trả về cho API Recommend."""
    query_time: float
    results: list


@app.get("/")
async def root():
    return {"message": "Product Recommender API", "version": "1.0.0"}


@app.get("/health")
async def health():
    """Kiểm tra tình trạng sức khỏe của hệ thống."""
    return {"status": "healthy", "embeddings_loaded": len(ids_cache) if ids_cache else 0}


@app.get("/images/{image_filename}")
async def get_image(image_filename: str):
    """
    API phục vụ ảnh sản phẩm: Tìm kiếm ảnh trong các thư mục dữ liệu cục bộ.
    """
    # Tìm trong bộ dữ liệu nén
    image_path = os.path.join("data_clothing/images_compressed", image_filename)
    
    if not os.path.exists(image_path):
        # Nếu không thấy, tìm trong các thư mục train/test cũ
        image_path = os.path.join("data/images/images/image_train", image_filename)
        if not os.path.exists(image_path):
            image_path = os.path.join("data/images/images/image_test", image_filename)
    
    if os.path.exists(image_path):
        return FileResponse(image_path)
    else:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh sản phẩm")


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(
    image: UploadFile = File(...),
    text: str = Form(""),
    top_k: int = Form(5),
    search_pool_size: int = Form(30),
    use_classification: bool = Form(True)
):
    """
    API chính: Nhận ảnh + text từ người dùng -> Trả về danh sách sản phẩm gợi ý.
    
    Args:
        top_k: Số lượng kết quả cuối cùng muốn nhận (chỉ những item có mô tả)
        search_pool_size: Số lượng ứng viên tìm kiếm ban đầu (mặc định: 30)
    """
    start_time = time.time()
    
    try:
        # 1. Lưu tạm ảnh người dùng gửi lên
        image_path = os.path.join(UPLOAD_DIR, f"{int(time.time() * 1000)}_{image.filename}")
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        predicted_label = None
        confidence = None
        
        # 2. Xử lý AI: Sử dụng pipeline 3 giai đoạn (Phân loại -> Lọc -> Xếp hạng)
        if use_classification and labels_cache is not None and texts_cache is not None:
            predicted_label, confidence, top_results = inference_service.get_recommendations_with_reranking(
                image_path, text, embeddings_cache, ids_cache, labels_cache, texts_cache,
                has_description=has_description_cache, k=top_k, search_pool_size=search_pool_size
            )
        else:
            # Nếu không có nhãn, chỉ tìm kiếm vector thuần túy
            query_embedding = inference_service.encode_query(image_path, text)
            top_results = inference_service.get_top_k(
                query_embedding, embeddings_cache, ids_cache, k=top_k
            )
        
        # 3. Lấy thông tin chi tiết (Designation, Path, v.v.) của các sản phẩm Top-K
        product_ids = [r['product_id'] for r in top_results]
        product_map = {}

        if db_manager:
            products = db_manager.get_products_by_ids(product_ids)
            product_map = {p['product_id']: p for p in products}
        elif product_data is not None:
            # Fallback sang tìm kiếm trong file CSV (Pandas)
            product_id_col = 'productid' if 'productid' in product_data.columns else 'image'
            products = product_data[product_data[product_id_col].astype(str).isin(product_ids)]
            for _, row in products.iterrows():
                pid = str(row[product_id_col])
                product_map[pid] = {
                    'product_id': pid,
                    'image_id': str(row.get('imageid', row.get('image', ''))),
                    'designation': str(row.get('designation', row.get('auto_description', ''))),
                    'description': str(row.get('description', row.get('auto_description', ''))),
                    'product_type_code': int(row.get('prdtypecode', row.get('label', -1))),
                    'image_path': str(row.get('image_path', row.get('image', '')))
                }
        
        # 4. Hợp nhất điểm số similarity vào thông tin sản phẩm
        final_results = []
        for r in top_results:
            pid = r['product_id']
            if pid in product_map:
                result = {**product_map[pid], 'similarity': r['similarity']}
                if 'image_similarity' in r:
                    result['image_similarity'] = r['image_similarity']
                if 'text_similarity' in r:
                    result['text_similarity'] = r['text_similarity']
                final_results.append(result)
        
        query_time = time.time() - start_time
        
        # 5. Lưu Log truy vấn vào Database để phân tích sau này
        if db_manager:
            db_manager.log_query(text, image_path, top_k, final_results, query_time)
        
        # Trả về kết quả cuối cùng cho Frontend
        response_data = {
            'query_time': query_time,
            'results': final_results
        }
        
        if predicted_label is not None:
            response_data['predicted_label'] = int(predicted_label)
            response_data['confidence'] = float(confidence)
        
        return response_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/product/{product_id}")
async def get_product(product_id: str):
    """Lấy chi tiết một sản phẩm cụ thể theo ID."""
    if db_manager:
        product = db_manager.get_product_by_id(product_id)
    elif product_data is not None:
        row = product_data[product_data['productid'].astype(str) == product_id]
        if len(row) > 0:
            row = row.iloc[0]
            product = {
                'product_id': str(row['productid']),
                'designation': str(row.get('designation', '')),
                'description': str(row.get('description', '')),
                'product_type_code': int(row.get('prdtypecode', -1)),
                'image_path': str(row.get('image_path', ''))
            }
        else: product = None
    else: product = None
    
    if not product:
        raise HTTPException(status_code=404, detail="Sản phẩm không tồn tại")
    return product


@app.get("/stats")
async def get_stats():
    """Lấy số liệu thống kê nhanh về hệ thống."""
    return {
        "total_products": len(ids_cache) if ids_cache else 0,
        "embedding_dimension": embeddings_cache.shape[1] if embeddings_cache is not None else 0
    }


if __name__ == "__main__":
    import uvicorn
    # Chạy server tại port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)