# Clothing Classification System Update

## Overview
The system has been updated to use the clothing dataset with a classification-first recommendation pipeline.

## Dataset
- **Location**: `/home/tran-dam-quoc-khanh/Documents/CV/data_clothing/`
- **Images**: `images_compressed/` (5,762 images)
- **Annotations**: `images.csv` (5,403 samples)
- **Classes**: 20 clothing categories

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
Not sure:     228
Hat:          171
Skirt:        155
Polo:         120
Undershirt:   118
Blazer:       109
Hoodie:       100
Body:          69
Other:         67
Top:           43
Blouse:        23
Skip:          12
```

## Architecture

### Three-Stage Recommendation Pipeline

1. **Classification**: Query image → Predicted clothing category
2. **Filter**: Keep only products matching predicted category
3. **Rerank**: Combined score using:
   - Image similarity (60% weight): Visual embedding matching
   - Text similarity (40% weight): BERT embedding of user prompt vs. product auto_description

### Model Components

- **Vision Encoder**: ResNet50 (pretrained on ImageNet)
- **Text Encoder**: BERT-base-uncased
- **Classification Head**: Linear layer (2048 → 20 classes)
- **Embedding Projection**: Joint 512-dimensional space

### Training

Multi-task learning with:
- **Triplet Loss**: For metric learning (image + text embeddings)
- **Cross-Entropy Loss**: For classification (weighted 0.5)

## Updated Files

### Core Modules

#### `src/dataset.py`
- Handles both old e-commerce format and new clothing format
- Auto-detects pre-processed CSV with `image_path` column
- Supports label-based filtering

#### `src/model.py`
- Added `num_classes` parameter to MultimodalProductEncoder
- New `forward_classify()` method for label prediction
- Classification head: `nn.Linear(vision_feature_dim, num_classes)`

#### `src/training.py`
- Updated `train_one_epoch()` with multi-task learning
- Added `evaluate_classification()` for accuracy measurement
- Returns detailed metrics: total_loss, triplet_loss, classification_loss

#### `backend/inference.py`
- New `classify_image()` method: Returns (predicted_label, confidence)
- New `compute_text_similarity()`: BERT-based semantic matching
- New `get_recommendations_with_reranking()`: Full 3-stage pipeline

#### `backend/main.py`
- Loads labels and text descriptions at startup
- Auto-detects clothing dataset format
- `/recommend` endpoint supports `use_classification` parameter
- Returns predicted_label, confidence, and detailed similarity scores

### Scripts

#### `scripts/prepare_clothing_data.py`
- Processes `images_descriptions.csv` → `images.csv`
- Creates numeric label encoding (0-19)
- Validates image file existence
- Generates `label_mapping.csv`

#### `scripts/train.py`
- Auto-detects clothing vs. e-commerce dataset
- Supports `--use_classification` flag
- Outputs both model weights and embeddings
- Reports classification accuracy per epoch

## Usage

### Training

```bash
# Train with classification on clothing dataset
python scripts/train.py --use_classification --epochs 5 --batch_size 32

# Output artifacts:
# - artifacts/embedding_db.pt (9,725 product embeddings)
# - artifacts/model_weights.pt (full model state dict)
```

### API Deployment

```bash
# Start backend (loads clothing dataset automatically)
cd /home/tran-dam-quoc-khanh/Documents/CV
export PRODUCT_CSV=data_clothing/images.csv
export EMBEDDING_FILE=artifacts/embedding_db.pt
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Start frontend
cd frontend
python3 -m http.server 3000
```

### API Request

```bash
curl -X POST "http://localhost:8000/recommend" \
  -F "image=@query_image.jpg" \
  -F "text=summer casual outfit" \
  -F "top_k=10" \
  -F "use_classification=true"
```

### Response Format

```json
{
  "query_time": 0.125,
  "predicted_label": 17,
  "confidence": 0.94,
  "results": [
    {
      "product_id": "1234",
      "similarity": 0.87,
      "image_similarity": 0.89,
      "text_similarity": 0.85,
      "designation": "Cotton T-shirt with print",
      "label": "T-Shirt",
      ...
    }
  ]
}
```

## Performance Metrics

### Classification Accuracy
- Measured on validation set
- Reported per epoch during training
- Target: >80% for well-represented classes

### Retrieval Metrics
- Recall@10: Proportion of relevant items in top-10
- Calculated using cosine similarity on embeddings

### Weights for Reranking
- Image similarity: 0.6 (primary signal)
- Text similarity: 0.4 (semantic refinement)
- Adjustable via API or config

## Future Improvements

1. **Handle Imbalanced Classes**: Apply class weights or oversampling for rare categories
2. **Fine-grained Attributes**: Extract color, pattern, material from descriptions
3. **Cross-modal Attention**: Replace simple concatenation with attention mechanisms
4. **User Feedback Loop**: Collect click data to refine rankings
5. **Description Quality**: Run batch Gemini generation on empty auto_description fields

## Files Modified

```
src/
  dataset.py         # Added clothing dataset support
  model.py           # Added classification head
  training.py        # Multi-task training loop
backend/
  inference.py       # 3-stage pipeline implementation
  main.py            # Classification-aware API
scripts/
  prepare_clothing_data.py  # New preprocessing script
  train.py           # Auto-detect dataset format
.env                 # Environment config for clothing dataset
```

## Training Status

Currently training with:
- 3 epochs
- Batch size: 32
- Training samples: 4,322 (80% of dataset)
- Validation samples: 5,403 (full dataset)
- Device: CUDA (GPU-accelerated)

Training logs: `training.log`
