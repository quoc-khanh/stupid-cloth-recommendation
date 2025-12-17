# Multimodal Product Recommendation (20-minute talk)

## Motivation
- E-commerce product discovery
- Multimodal signals: images + text

## Data & Preprocessing
- CSVs: train/test products, labels
- Images under `images/images/...`
- Sampling 20% of train for demo

## Model
- Vision: ResNet-50 (frozen)
- Text: BERT-base (fine-tuned)
- Fusion + Projection: 512-d normalized embedding
- Triplet loss objective

## Training Pipeline
- Dataloaders (train/test/all)
- In-batch triplet mining
- Adam optimizer

## Evaluation
- Cosine similarity retrieval
- Recall@10 proxy
- Qualitative nearest neighbors

## Demo
- Train: `python scripts/train.py ...`
- Recommend: `python scripts/recommend.py --query_id ...`

## Results & Insights
- Examples of good matches
- Limitations & failure cases

## Future Work
- Hard-negative mining
- Better fusion (attention)
- Add video modality

## Team & Timeline
- ≤ 5 members, submission by 15/12
- Presentations 15–19/12
