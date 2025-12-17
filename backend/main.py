"""
FastAPI backend for product recommendation system.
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

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize services
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', 5432)),
    'dbname': os.getenv('DB_NAME', 'product_recommender'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

db_manager = None
inference_service = InferenceService()

# Load embeddings cache at startup
embeddings_cache = None
ids_cache = None
product_data = None
labels_cache = None
texts_cache = None


@app.on_event("startup")
async def startup_event():
    global embeddings_cache, ids_cache, db_manager, product_data, labels_cache, texts_cache, inference_service
    print("Loading embeddings from file...")
    
    # Try to load from embedding file directly if DB not available
    embedding_file = os.getenv('EMBEDDING_FILE', 'artifacts/embedding_db.pt')
    if os.path.exists(embedding_file):
        import torch
        import pandas as pd
        import numpy as np
        blob = torch.load(embedding_file, weights_only=False)
        embeddings_cache = blob['embeddings'].numpy()
        ids_cache = blob['ids']
        print(f"Loaded {len(ids_cache)} product embeddings from file.")
        
        # Load product metadata from CSV
        csv_file = os.getenv('PRODUCT_CSV', 'data/all_products.csv')
        if os.path.exists(csv_file):
            product_data = pd.read_csv(csv_file)
            print(f"Loaded {len(product_data)} product metadata from CSV.")
            
            # Extract labels and texts for classification/reranking
            if 'label' in product_data.columns:
                labels_cache = product_data['prdtypecode'].values  # Use numeric labels
                texts_cache = product_data['auto_description'].fillna('').values
                
                # Get number of unique classes and reinitialize inference service with model weights
                num_classes = len(product_data['prdtypecode'].unique())
                model_weights = os.getenv('MODEL_WEIGHTS', 'artifacts/model_weights.pt')
                inference_service = InferenceService(
                    model_path=model_weights if os.path.exists(model_weights) else None,
                    num_classes=num_classes
                )
                print(f"Initialized classification with {num_classes} classes.")
    
    # Try to connect to database
    try:
        db_manager = DatabaseManager(**DB_CONFIG)
        print("Database connection successful.")
    except Exception as e:
        print(f"Database unavailable, using file-based mode: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    if db_manager:
        db_manager.close()


class RecommendationResponse(BaseModel):
    query_time: float
    results: list


@app.get("/")
async def root():
    return {"message": "Product Recommender API", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "healthy", "embeddings_loaded": len(ids_cache) if ids_cache else 0}


@app.get("/images/{image_filename}")
async def get_image(image_filename: str):
    """Serve product images from the clothing dataset."""
    image_path = os.path.join("data_clothing/images_compressed", image_filename)
    
    if not os.path.exists(image_path):
        # Try fallback to old dataset path
        image_path = os.path.join("data/images/images/image_train", image_filename)
        if not os.path.exists(image_path):
            image_path = os.path.join("data/images/images/image_test", image_filename)
    
    if os.path.exists(image_path):
        return FileResponse(image_path)
    else:
        raise HTTPException(status_code=404, detail="Image not found")


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(
    image: UploadFile = File(...),
    text: str = Form(""),
    top_k: int = Form(5),
    use_classification: bool = Form(True)
):
    """
    Upload an image and text description to get product recommendations.
    If use_classification=True, uses 3-stage pipeline: classify → filter → rerank
    """
    start_time = time.time()
    
    try:
        # Save uploaded image
        image_path = os.path.join(UPLOAD_DIR, f"{int(time.time() * 1000)}_{image.filename}")
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        predicted_label = None
        confidence = None
        
        # Use classification-based pipeline if labels are available
        if use_classification and labels_cache is not None and texts_cache is not None:
            print(f"Using classification pipeline: labels_cache={len(labels_cache)}, texts_cache={len(texts_cache)}")
            predicted_label, confidence, top_results = inference_service.get_recommendations_with_reranking(
                image_path, text, embeddings_cache, ids_cache, labels_cache, texts_cache, k=top_k
            )
            print(f"Classification result: label={predicted_label}, confidence={confidence}, results={len(top_results)}")
        else:
            # Fallback to original embedding-only approach
            query_embedding = inference_service.encode_query(image_path, text)
            top_results = inference_service.get_top_k(
                query_embedding, embeddings_cache, ids_cache, k=top_k
            )
        
        # Fetch product details
        product_ids = [r['product_id'] for r in top_results]
        
        if db_manager:
            # Use database
            products = db_manager.get_products_by_ids(product_ids)
            product_map = {p['product_id']: p for p in products}
        elif product_data is not None:
            # Use CSV data
            product_id_col = 'productid' if 'productid' in product_data.columns else 'image'
            products = product_data[product_data[product_id_col].astype(str).isin(product_ids)]
            product_map = {}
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
        else:
            product_map = {}
        
        # Merge results
        final_results = []
        for r in top_results:
            pid = r['product_id']
            if pid in product_map:
                result = {**product_map[pid], 'similarity': r['similarity']}
                # Add detailed scores if available
                if 'image_similarity' in r:
                    result['image_similarity'] = r['image_similarity']
                if 'text_similarity' in r:
                    result['text_similarity'] = r['text_similarity']
                final_results.append(result)
        
        query_time = time.time() - start_time
        
        # Log query
        if db_manager:
            db_manager.log_query(text, image_path, top_k, final_results, query_time)
        
        response_data = {
            'query_time': query_time,
            'results': final_results
        }
        
        # Add classification info if available
        if predicted_label is not None:
            response_data['predicted_label'] = int(predicted_label)
            response_data['confidence'] = float(confidence)
        
        return response_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/product/{product_id}")
async def get_product(product_id: str):
    """Get product details by ID."""
    if db_manager:
        product = db_manager.get_product_by_id(product_id)
    elif product_data is not None:
        row = product_data[product_data['productid'].astype(str) == product_id]
        if len(row) > 0:
            row = row.iloc[0]
            product = {
                'product_id': str(row['productid']),
                'image_id': str(row.get('imageid', '')),
                'designation': str(row.get('designation', '')),
                'description': str(row.get('description', '')),
                'product_type_code': int(row.get('prdtypecode', -1)),
                'image_path': str(row.get('image_path', ''))
            }
        else:
            product = None
    else:
        product = None
    
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    return product


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    return {
        "total_products": len(ids_cache) if ids_cache else 0,
        "embedding_dimension": embeddings_cache.shape[1] if embeddings_cache is not None else 0
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
