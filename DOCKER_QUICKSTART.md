# Clothing Recommendation System - Docker Quick Start

A multimodal clothing recommendation system using ResNet50 + BERT with classification-based filtering and semantic reranking.

## 🚀 Quick Start with Docker

### Prerequisites
- Docker (>= 20.10)
- Docker Compose (>= 2.0)
- At least 4GB of free RAM
- 10GB of free disk space

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd CV
```

### 2. Download Required Files

**Important**: You need to download the pre-trained model and dataset before running:

#### Option A: Download from Release (Recommended)
Download these files from the GitHub Releases page and place them in the correct directories:

- `artifacts/embedding_db.pt` - Product embeddings (62MB)
- `artifacts/model_weights.pt` - Trained model weights (500MB)
- `data_clothing/images.csv` - Product metadata (1MB)
- `data_clothing/images_compressed/*.jpg` - Product images (compressed, ~2GB)

#### Option B: Train Your Own Model
If you want to train from scratch:
```bash
# Install Python dependencies locally
pip install -r requirements.txt

# Prepare the clothing dataset
python scripts/prepare_clothing_data.py

# Train the model (requires GPU, ~30 minutes)
python scripts/train.py --use_classification --epochs 5 --batch_size 32
```

### 3. Start the Application
```bash
docker-compose up --build
```

This will:
- Build the backend API container
- Start the frontend nginx server
- Set up the complete system

### 4. Access the Application

Open your browser and navigate to:
- **Frontend UI**: http://localhost:3000
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 5. Stop the Application
```bash
docker-compose down
```

## 📁 Project Structure

```
CV/
├── artifacts/                    # Model artifacts (download required)
│   ├── embedding_db.pt          # Product embeddings
│   └── model_weights.pt         # Trained model
├── backend/                      # FastAPI backend
│   ├── main.py                  # API endpoints
│   ├── inference.py             # Model inference
│   └── database.py              # Database operations
├── frontend/                     # Web UI
│   └── index.html               # Single-page application
├── src/                         # Core ML modules
│   ├── model.py                 # Neural network architecture
│   ├── dataset.py               # Data loading
│   └── training.py              # Training utilities
├── data_clothing/               # Dataset (download required)
│   ├── images.csv               # Product metadata
│   ├── images_compressed/       # Product images
│   └── label_mapping.csv        # Label encodings
├── docker-compose.yml           # Docker orchestration
├── Dockerfile                   # Backend container
└── nginx.conf                   # Frontend server config
```

## 🎯 Features

### 1. **Classification-First Recommendation**
- Predicts clothing category (T-Shirt, Pants, Dress, etc.)
- Filters candidates by predicted label
- 56.7% classification accuracy on 20 classes

### 2. **Multimodal Similarity**
- **Image Similarity**: ResNet50 visual features (60% weight)
- **Text Similarity**: BERT semantic matching (40% weight)
- Combined scoring for final ranking

### 3. **Web Interface**
- Drag & drop image upload
- Text prompt input for semantic search
- Real-time results with similarity scores
- Product image display

## 🔧 Configuration

### Environment Variables

Edit `docker-compose.yml` to customize:

```yaml
environment:
  PRODUCT_CSV: data_clothing/images.csv        # Dataset path
  EMBEDDING_FILE: artifacts/embedding_db.pt    # Embeddings path
  MODEL_WEIGHTS: artifacts/model_weights.pt    # Model weights path
```

### Port Configuration

Change ports in `docker-compose.yml`:

```yaml
ports:
  - "8000:8000"  # API port
  - "3000:80"    # Frontend port
```

## 📊 Dataset Information

- **Total Products**: 5,403 clothing items
- **Categories**: 20 classes (T-Shirt, Pants, Dress, Shoes, etc.)
- **Images**: Compressed JPEG format, ~400x533px
- **Descriptions**: Auto-generated using Gemini AI

### Label Distribution
```
T-Shirt:    1,011 samples
Longsleeve:   699
Pants:        692
Shoes:        431
Shirt:        378
Dress:        357
Outwear:      312
Shorts:       308
```

## 🧪 Testing the API

### Using curl
```bash
# Health check
curl http://localhost:8000/health

# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -F "image=@/path/to/image.jpg" \
  -F "text=casual summer outfit" \
  -F "top_k=10"
```

### Using Python
```python
import requests

# Upload image and get recommendations
files = {'image': open('shirt.jpg', 'rb')}
data = {'text': 'casual cotton tshirt', 'top_k': 5}
response = requests.post('http://localhost:8000/recommend', files=files, data=data)
results = response.json()

print(f"Query time: {results['query_time']:.2f}s")
print(f"Predicted label: {results.get('predicted_label')}")
for i, product in enumerate(results['results']):
    print(f"{i+1}. Similarity: {product['similarity']:.3f}")
```

## 🐛 Troubleshooting

### Container fails to start
```bash
# Check logs
docker-compose logs api
docker-compose logs frontend

# Rebuild from scratch
docker-compose down
docker-compose build --no-cache
docker-compose up
```

### Missing artifacts error
Make sure you've downloaded:
- `artifacts/embedding_db.pt`
- `artifacts/model_weights.pt`
- `data_clothing/images.csv`
- `data_clothing/images_compressed/` folder with images

### Out of memory
Increase Docker memory allocation:
- Docker Desktop → Settings → Resources → Memory (set to at least 4GB)

### Port already in use
Change ports in `docker-compose.yml` or stop conflicting services:
```bash
# Check what's using port 8000
lsof -i :8000
# Or on Windows
netstat -ano | findstr :8000
```

## 🔒 Production Deployment

For production use:

1. **Use proper secrets management**
   ```yaml
   environment:
     DB_PASSWORD: ${DB_PASSWORD}  # From .env file
   ```

2. **Enable HTTPS** with Let's Encrypt
   - Add Caddy or Traefik reverse proxy
   - Configure SSL certificates

3. **Scale with replicas**
   ```bash
   docker-compose up --scale api=3
   ```

4. **Add persistent volumes** for uploads
   ```yaml
   volumes:
     - uploads:/app/uploads
   ```

5. **Set up monitoring** with Prometheus/Grafana

## 📝 Model Architecture

- **Vision Encoder**: ResNet50 (pretrained on ImageNet)
- **Text Encoder**: BERT-base-uncased
- **Classification Head**: Linear(2048 → 20 classes)
- **Embedding Dimension**: 512
- **Training**: Multi-task learning (Triplet Loss + Cross-Entropy)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Computer Vision course project
- Dataset: Clothing classification dataset with auto-generated descriptions
- Models: PyTorch, Transformers (Hugging Face)
- Deployment: FastAPI, Docker, Nginx

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Happy Coding! 🚀**
