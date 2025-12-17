#!/bin/bash
# Quick start script for local development (without Docker)

set -e

echo "=========================================="
echo "Product Recommender - Local Setup"
echo "=========================================="

# Check if venv exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate venv
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt -r requirements-prod.txt

# Check if embeddings exist
if [ ! -f "artifacts/embedding_db.pt" ]; then
    echo "❌ Embeddings not found. Please run: python scripts/train.py --data_root ./data --epochs 5"
    exit 1
fi

# Check if merged data exists
if [ ! -f "data/all_products.csv" ]; then
    echo "Merging datasets..."
    python scripts/merge_data.py
fi

# Check PostgreSQL
if ! command -v psql &> /dev/null; then
    echo "⚠️  PostgreSQL not found. Install it or use Docker: docker-compose up -d postgres"
    echo "Continuing anyway (you can set up DB later)..."
fi

# Start API
echo ""
echo "=========================================="
echo "Starting API server on http://localhost:8000"
echo "=========================================="
echo ""
echo "API Endpoints:"
echo "  - http://localhost:8000/docs (Swagger UI)"
echo "  - http://localhost:8000/health"
echo ""
echo "Frontend:"
echo "  Open another terminal and run:"
echo "  cd frontend && python -m http.server 3000"
echo "  Then visit: http://localhost:3000"
echo ""
echo "Database setup:"
echo "  docker-compose up -d postgres"
echo "  python database/ingest_data.py --data_csv data/all_products.csv --embedding_file artifacts/embedding_db.pt"
echo ""
echo "Press Ctrl+C to stop..."
echo ""

cd /home/tran-dam-quoc-khanh/Documents/CV
PYTHONPATH=/home/tran-dam-quoc-khanh/Documents/CV uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
