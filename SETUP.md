# Complete Setup Guide

## Prerequisites Checklist
- [ ] Python 3.10 or higher installed
- [ ] pip and venv available
- [ ] Docker and Docker Compose (for containerized deployment)
- [ ] 8GB+ RAM recommended
- [ ] 10GB+ disk space for data and models

## Option 1: Quick Docker Setup (Recommended)

### Step 1: Install Docker
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install docker.io docker-compose

# Start Docker
sudo systemctl start docker
sudo usermod -aG docker $USER
```

### Step 2: Prepare Data
```bash
cd /home/tran-dam-quoc-khanh/Documents/CV

# Activate virtual environment
source .venv/bin/activate

# Install dependencies (already done)
pip install -r requirements.txt -r requirements-prod.txt

# Merge datasets (already done)
python scripts/merge_data.py
```

### Step 3: Start Services
```bash
# Start PostgreSQL, API, and Frontend
docker-compose up -d

# Check status
docker-compose ps
```

### Step 4: Load Database
```bash
# Ingest all products and embeddings
python database/ingest_data.py \
  --data_csv data/all_products.csv \
  --embedding_file artifacts/embedding_db.pt \
  --db_host localhost \
  --db_port 5432 \
  --db_name product_recommender \
  --db_user postgres \
  --db_password postgres
```

### Step 5: Test
```bash
# Check API health
curl http://localhost:8000/health

# Check frontend
open http://localhost:3000
```

## Option 2: Local Development (No Docker)

### Step 1: Install PostgreSQL
```bash
# Ubuntu/Debian
sudo apt-get install postgresql postgresql-contrib

# Start PostgreSQL
sudo systemctl start postgresql
sudo systemctl enable postgresql
```

### Step 2: Create Database
```bash
sudo -u postgres psql
```
```sql
CREATE DATABASE product_recommender;
CREATE USER postgres WITH PASSWORD 'postgres';
GRANT ALL PRIVILEGES ON DATABASE product_recommender TO postgres;
\q
```

### Step 3: Initialize Schema
```bash
sudo -u postgres psql product_recommender < database/schema.sql
```

### Step 4: Setup Python Environment
```bash
cd /home/tran-dam-quoc-khanh/Documents/CV

# Create and activate venv (already done)
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt -r requirements-prod.txt
```

### Step 5: Prepare Data
```bash
# Merge datasets (already done)
python scripts/merge_data.py

# Train model if not done
# python scripts/train.py --data_root ./data --epochs 5
```

### Step 6: Load Database
```bash
python database/ingest_data.py \
  --data_csv data/all_products.csv \
  --embedding_file artifacts/embedding_db.pt \
  --db_host localhost \
  --db_port 5432
```

### Step 7: Start API
```bash
# Option A: Use start script
./start.sh

# Option B: Manual start
export PYTHONPATH=/home/tran-dam-quoc-khanh/Documents/CV
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 8: Start Frontend (New Terminal)
```bash
cd /home/tran-dam-quoc-khanh/Documents/CV/frontend
python -m http.server 3000
```

### Step 9: Open Browser
Navigate to: http://localhost:3000

## Testing the System

### 1. Test API Directly
```bash
# Health check
curl http://localhost:8000/health

# Get product
curl http://localhost:8000/product/1711734527

# Stats
curl http://localhost:8000/stats

# Recommendation (with image)
curl -X POST http://localhost:8000/recommend \
  -F "image=@path/to/test_image.jpg" \
  -F "text=running shoes" \
  -F "top_k=5"
```

### 2. Test Web UI
1. Open http://localhost:3000
2. Drag and drop an image or click to upload
3. Enter description (optional)
4. Set number of recommendations
5. Click "Find Similar Products"
6. View results with similarity scores

### 3. Test Database
```bash
# Connect to database
docker-compose exec postgres psql -U postgres -d product_recommender

# Or locally
psql -U postgres -d product_recommender
```
```sql
-- Check data
SELECT COUNT(*) FROM products;
SELECT COUNT(*) FROM embeddings;
SELECT * FROM products LIMIT 5;
SELECT * FROM query_logs ORDER BY created_at DESC LIMIT 10;
```

## Common Issues and Solutions

### Issue: Port already in use
```bash
# Check what's using the port
sudo lsof -i :8000
sudo lsof -i :3000
sudo lsof -i :5432

# Kill the process or change ports in docker-compose.yml
```

### Issue: Database connection refused
```bash
# Check PostgreSQL is running
docker-compose ps postgres

# Check logs
docker-compose logs postgres

# Restart
docker-compose restart postgres
```

### Issue: API can't load embeddings
```bash
# Check file exists and is readable
ls -lh artifacts/embedding_db.pt

# Check API logs
docker-compose logs api
```

### Issue: Frontend can't reach API (CORS error)
Edit `frontend/index.html` and update API_URL:
```javascript
const API_URL = 'http://localhost:8000';  // or your server IP
```

### Issue: Out of memory
Reduce batch size in ingestion:
```bash
python database/ingest_data.py ... --batch_size 100
```

### Issue: Slow queries
Add indexes:
```sql
CREATE INDEX idx_products_designation ON products(designation);
CREATE INDEX idx_products_description ON products(description);
```

## Performance Optimization

### 1. Database
```sql
-- Analyze tables
ANALYZE products;
ANALYZE embeddings;

-- Vacuum
VACUUM FULL;
```

### 2. API
- Use GPU for inference (if available)
- Increase connection pool size in `backend/database.py`
- Enable caching with Redis

### 3. Frontend
- Compress images before upload
- Add loading states
- Implement pagination

## Monitoring

### View Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f api
docker-compose logs -f postgres
```

### Database Stats
```sql
SELECT 
    COUNT(*) as total_queries,
    AVG(query_time) as avg_time,
    MAX(query_time) as max_time
FROM query_logs;

SELECT 
    DATE(created_at) as date,
    COUNT(*) as queries_per_day
FROM query_logs
GROUP BY DATE(created_at)
ORDER BY date DESC;
```

## Production Deployment

### Security
1. Change default passwords in `docker-compose.yml`
2. Use environment variables for secrets
3. Enable HTTPS (nginx + Let's Encrypt)
4. Add authentication middleware
5. Implement rate limiting

### Scaling
1. Use PgBouncer for connection pooling
2. Deploy multiple API replicas
3. Add Redis for caching
4. Use CDN for static assets
5. Consider vector database for large scale (Milvus, Weaviate)

### Backup
```bash
# Backup database
docker-compose exec postgres pg_dump -U postgres product_recommender > backup.sql

# Restore
docker-compose exec -T postgres psql -U postgres product_recommender < backup.sql
```

## Next Steps

1. **Add Authentication**: Implement JWT tokens for API access
2. **Add Analytics**: Track popular queries and recommendations
3. **Improve UI**: Add filters, pagination, and advanced search
4. **Model Updates**: Retrain with more data and better hyperparameters
5. **Mobile App**: Build React Native or Flutter app
6. **A/B Testing**: Compare different models and ranking strategies

## Support

For issues, check:
- API docs: http://localhost:8000/docs
- Logs: `docker-compose logs`
- Database: `psql -U postgres -d product_recommender`
- Test script: `python scripts/test_setup.py`
