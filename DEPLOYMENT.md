# Production Deployment Guide

## Overview
This is a production-ready product recommendation system with:
- PostgreSQL database for structured storage
- FastAPI backend for REST API
- Modern web UI for image+text queries
- Docker Compose orchestration

## Architecture
```
Frontend (Nginx) → API (FastAPI) → Database (PostgreSQL)
                       ↓
                  Inference Service (PyTorch)
```

## Prerequisites
- Docker & Docker Compose
- Python 3.10+ (for local development)
- PostgreSQL 15+ (if not using Docker)

## Quick Start (Docker)

### 1. Prepare Data
```bash
# Merge datasets
python scripts/merge_data.py

# Train model (if not already done)
python scripts/train.py --data_root ./data --epochs 5
```

### 2. Start Services
```bash
docker-compose up -d
```

This starts:
- PostgreSQL on port 5432
- API on port 8000
- Frontend on port 3000

### 3. Load Data into Database
```bash
# Install production dependencies
pip install -r requirements-prod.txt

# Ingest data
python database/ingest_data.py \
  --data_csv data/all_products.csv \
  --embedding_file artifacts/embedding_db.pt \
  --db_host localhost \
  --db_port 5432 \
  --db_name product_recommender \
  --db_user postgres \
  --db_password postgres
```

### 4. Access UI
Open browser to: http://localhost:3000

## Manual Setup (Without Docker)

### 1. Install PostgreSQL
```bash
sudo apt-get install postgresql-15
```

### 2. Create Database
```bash
sudo -u postgres createdb product_recommender
sudo -u postgres psql product_recommender < database/schema.sql
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt -r requirements-prod.txt
```

### 4. Configure Environment
```bash
export DB_HOST=localhost
export DB_PORT=5432
export DB_NAME=product_recommender
export DB_USER=postgres
export DB_PASSWORD=postgres
```

### 5. Ingest Data
```bash
python scripts/merge_data.py
python database/ingest_data.py \
  --data_csv data/all_products.csv \
  --embedding_file artifacts/embedding_db.pt
```

### 6. Start API
```bash
cd /path/to/CV
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Serve Frontend
```bash
cd frontend
python -m http.server 3000
```

## API Endpoints

### POST /recommend
Upload image and text to get recommendations.
```bash
curl -X POST http://localhost:8000/recommend \
  -F "image=@product.jpg" \
  -F "text=red shoes" \
  -F "top_k=5"
```

### GET /product/{product_id}
Get product details.
```bash
curl http://localhost:8000/product/1711734527
```

### GET /stats
System statistics.
```bash
curl http://localhost:8000/stats
```

### GET /health
Health check.
```bash
curl http://localhost:8000/health
```

## Database Schema

### products
- product_id (PK)
- image_id
- designation
- description
- product_type_code
- image_path
- timestamps

### embeddings
- id (PK)
- product_id (FK)
- embedding (bytea)
- embedding_dim
- model_version

### query_logs
- id (PK)
- query_text
- query_image_path
- top_k
- results (JSONB)
- query_time

## Performance Tuning

### Database
- Index on product_id and product_type_code
- Connection pooling (10 connections)
- Batch inserts during ingestion

### API
- Embeddings cached in memory at startup
- Async file uploads
- CORS configured for production

### Model
- GPU inference if available
- Batch inference for multiple queries

## Monitoring

### Database Stats
```sql
SELECT COUNT(*) FROM products;
SELECT COUNT(*) FROM embeddings;
SELECT AVG(query_time) FROM query_logs;
```

### API Logs
```bash
docker-compose logs -f api
```

### Frontend Access
```bash
docker-compose logs -f frontend
```

## Security Considerations
- Change default PostgreSQL password
- Use environment variables for secrets
- Enable HTTPS in production
- Add authentication middleware
- Rate limiting on API endpoints

## Troubleshooting

### Database connection failed
Check PostgreSQL is running:
```bash
docker-compose ps postgres
```

### API crashes on startup
Ensure embeddings are loaded:
```bash
ls -lh artifacts/embedding_db.pt
```

### Frontend can't reach API
Check CORS settings and API_URL in frontend/index.html

### Slow queries
Monitor database:
```bash
docker-compose exec postgres psql -U postgres -d product_recommender
```

## Scaling
- Use PgBouncer for connection pooling
- Deploy API replicas behind load balancer
- Use Redis for embedding cache
- Implement vector database (Milvus/Pinecone) for large scale
