# Multimodal Clothing Recommendation System 👔

A production-ready multimodal recommendation system for clothing items using **ResNet50 + BERT** with classification-based filtering and semantic reranking.

## 🚀 Quick Start with Docker

**The easiest way to run this project:**

👉 **See [QUICK_START.md](QUICK_START.md) for the simplest guide**  
👉 **See [DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md) for complete instructions**

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd CV

# 2. Download required files (see DOCKER_QUICKSTART.md for links)
#    - artifacts/embedding_db.pt (62MB)
#    - artifacts/model_weights.pt (500MB)  
#    - data_clothing/images.csv (1MB)
#    - data_clothing/images_compressed/*.jpg (~2GB)

# 3. Start the application
docker compose up --build

# 4. Open your browser to http://localhost:3000
```

That's it! The system will be ready to use.

## 📊 What This System Does

Upload a clothing image (or describe what you want), and the system will:

1. **Classify** the clothing category (T-Shirt, Pants, Dress, Shoes, etc.)
2. **Filter** to similar items in that category
3. **Rerank** by combining visual similarity (60%) + text description match (40%)

### Performance
- **Classification Accuracy**: 56.7% on 20 clothing categories
- **Recall@10**: 97% - finds relevant items in top 10 results
- **Dataset**: 5,403 clothing items with AI-generated descriptions
- **Inference Time**: ~7-8 seconds per query

## ✨ Features

- ✅ **Smart Classification**: Predicts clothing type before searching
- ✅ **Multimodal Search**: Understands both images and text descriptions
- ✅ **Modern Web UI**: Drag-and-drop image upload with instant results
- ✅ **Product Images**: Real product photos displayed in recommendations
- ✅ **One-Command Deploy**: Docker Compose handles everything
- ✅ **Production Ready**: Nginx, healthchecks, proper error handling

## 📁 Project Structure

```
CV/
├── artifacts/              # Model weights & embeddings (download required)
│   ├── embedding_db.pt    # Precomputed product embeddings (62MB)
│   └── model_weights.pt   # Trained classification model (500MB)
├── backend/                # FastAPI REST API
│   ├── main.py            # API endpoints & image serving
│   └── inference.py       # 3-stage recommendation pipeline
├── frontend/               # Web UI
│   └── index.html         # Single-page app with drag-and-drop
├── src/                    # Core ML modules
│   ├── model.py           # ResNet50 + BERT + Classification head
│   ├── dataset.py         # Clothing dataset loader
│   └── training.py        # Multi-task training loop
├── data_clothing/          # Dataset (download required)
│   ├── images.csv         # Product metadata (5,403 items)
│   ├── images_compressed/ # Product images (JPEG, ~400x533px)
│   └── label_mapping.csv  # Category name to ID mapping
├── scripts/                # CLI utilities
│   ├── train.py           # Train the model from scratch
│   ├── prepare_clothing_data.py  # Preprocess dataset
│   └── test_clothing_pipeline.py # Test the full pipeline
├── docker-compose.yml      # Multi-container orchestration
├── Dockerfile              # Backend container definition
└── nginx.conf              # Frontend server configuration
```

## 🎯 Technical Architecture

### Model Components
- **Vision Encoder**: ResNet50 (pretrained on ImageNet) → 2048-dim features
- **Text Encoder**: BERT-base-uncased → 768-dim embeddings
- **Classification Head**: Linear layer → 20 clothing categories
- **Embedding Dimension**: 512-d L2-normalized vectors
- **Training**: Multi-task learning (Triplet Loss + Cross-Entropy)

### 3-Stage Recommendation Pipeline
```
1. Classification: Forward pass through ResNet50 + classifier
   ↓ Predicted label (e.g., "T-Shirt") with 70.4% confidence

2. Filtering: Query embedding database for same category
   ↓ Candidates narrowed from 5,403 to ~1,000 items

3. Reranking: Combine similarities
   - Image similarity: 60% weight (cosine of ResNet features)
   - Text similarity: 40% weight (cosine of BERT embeddings)
   ↓ Final top-K results with combined scores
```

### API Endpoints
- `POST /recommend` - Upload image + text, get recommendations
- `GET /images/{filename}` - Serve product images
- `GET /health` - System health check (returns embedding count)

## 🛠️ Development Setup

### Prerequisites
- Python 3.10+
- PyTorch 2.9+ with CUDA (for training)
- 4GB+ RAM
- 10GB disk space

### Local Installation
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Prepare dataset
python scripts/prepare_clothing_data.py

# Train model (requires GPU, ~30 minutes)
python scripts/train.py --use_classification --epochs 5 --batch_size 32
```

### Run Without Docker
```bash
# Terminal 1: Start backend
export PRODUCT_CSV=data_clothing/images.csv
export EMBEDDING_FILE=artifacts/embedding_db.pt
export MODEL_WEIGHTS=artifacts/model_weights.pt
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start frontend
cd frontend
python -m http.server 3000

# Open http://localhost:3000
```

## 📖 Dataset Information

### Clothing Categories (20 classes)
```
T-Shirt:      1,011 samples    Dress:        357
Longsleeve:     699            Outwear:      312
Pants:          692            Shorts:       308
Shoes:          431            Skirt:        267
Shirt:          378            ...and 11 more
```

### Data Format
**images_descriptions.csv**:
- `image`: Filename (e.g., "1000002.jpg")
- `sender_id`: Uploader ID
- `label`: Category name (e.g., "T-Shirt")
- `kids`: Boolean (kids clothing)
- `auto_description`: AI-generated product description

**images.csv** (preprocessed):
- `image_path`: Path to image file
- `designation`: Product name
- `description`: Full text description
- `label`: Numeric category ID (0-19)

## 🧪 Testing

### Test the API
```bash
# Health check
curl http://localhost:8000/health

# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -F "image=@test_shirt.jpg" \
  -F "text=casual cotton t-shirt" \
  -F "top_k=10"
```

### Test the Pipeline
```bash
# Run full end-to-end test
python scripts/test_clothing_pipeline.py
```

## 🐛 Troubleshooting

### "Missing artifacts" error
Download the required files:
- `artifacts/embedding_db.pt`
- `artifacts/model_weights.pt`
- `data_clothing/` folder

See [DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md) for download links.

### Docker container fails
```bash
# Check logs
docker-compose logs api

# Rebuild from scratch
docker-compose down
docker-compose build --no-cache
docker-compose up
```

### Out of memory
- Increase Docker memory limit to 4GB+
- Reduce batch size during training

### Port already in use
```bash
# Change ports in docker-compose.yml
ports:
  - "8001:8000"  # API
  - "3001:80"    # Frontend
```

## 📚 Additional Documentation

- **[DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md)** - Complete Docker deployment guide
- **[API.md](API.md)** - API documentation and examples
- **[DEPLOYMENT.md](DEPLOYMENT.md)** - Production deployment instructions
- **[SETUP.md](SETUP.md)** - Development environment setup
- **[reports/final_report.md](reports/final_report.md)** - Technical report

## 🎓 Academic Context

This project was developed for a **Computer Vision course** final project. The goal was to build a production-ready multimodal recommendation system that:
- Uses deep learning for both vision and language understanding
- Implements efficient similarity search with embeddings
- Provides a user-friendly web interface
- Can be easily deployed and scaled

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.

## 🙏 Acknowledgments

- **Course**: Computer Vision (CV) Final Project
- **Dataset**: Clothing images with auto-generated descriptions using Google Gemini API
- **Models**: PyTorch, Transformers (Hugging Face), torchvision
- **Framework**: FastAPI, Docker, Nginx

---

**Made with ❤️ for Computer Vision course**

For questions or issues, please open a GitHub issue.
