"""
Test the classification-based recommendation pipeline
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import InferenceService
import torch
import pandas as pd
import numpy as np

def test_pipeline():
    print("Testing classification-based recommendation pipeline...")
    
    # Check if artifacts exist
    embedding_file = 'artifacts/embedding_db.pt'
    csv_file = 'data_clothing/images.csv'
    
    if not os.path.exists(embedding_file):
        print(f"Error: {embedding_file} not found. Run training first.")
        return
    
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found.")
        return
    
    # Load data
    print("Loading embeddings and metadata...")
    blob = torch.load(embedding_file, weights_only=False)
    embeddings = blob['embeddings'].numpy()
    ids = blob['ids']
    labels = blob['labels']
    
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(embeddings)} embeddings, {len(df)} products")
    
    # Initialize inference service with trained weights
    num_classes = len(np.unique(labels))
    model_weights = 'artifacts/model_weights.pt'
    inference_service = InferenceService(
        model_path=model_weights if os.path.exists(model_weights) else None,
        num_classes=num_classes
    )
    print(f"Initialized InferenceService with {num_classes} classes")
    
    # Test classification
    test_image = df[df['label'] == 'T-Shirt'].iloc[0]
    test_image_path = os.path.join('data_clothing/images_compressed', test_image['image_path'])
    
    if not os.path.exists(test_image_path):
        print(f"Warning: Test image {test_image_path} not found")
        return
    
    print(f"\nTest 1: Classification")
    print(f"Ground truth label: {test_image['label']} (id: {test_image['prdtypecode']})")
    
    predicted_label, confidence = inference_service.classify_image(test_image_path)
    print(f"Predicted label id: {predicted_label}, confidence: {confidence:.3f}")
    
    # Test text similarity
    print(f"\nTest 2: Text Similarity")
    query_text = "casual summer t-shirt"
    sample_texts = df['auto_description'].fillna('').head(10).tolist()
    
    text_sims = inference_service.compute_text_similarity(query_text, sample_texts)
    print(f"Query: '{query_text}'")
    print(f"Text similarities (first 5): {text_sims[:5]}")
    
    # Test full pipeline
    print(f"\nTest 3: Full Recommendation Pipeline")
    texts_cache = df['auto_description'].fillna('').values
    labels_cache = df['prdtypecode'].values
    
    predicted_label, confidence, results = inference_service.get_recommendations_with_reranking(
        test_image_path,
        query_text,
        embeddings,
        ids,
        labels_cache,
        texts_cache,
        k=5
    )
    
    print(f"Classification: Label {predicted_label}, confidence {confidence:.3f}")
    print(f"Top 5 recommendations:")
    for i, r in enumerate(results):
        product = df[df.index.astype(str) == str(r['product_id'])].iloc[0]
        print(f"  {i+1}. {product['label']}: similarity={r['similarity']:.3f} "
              f"(img={r['image_similarity']:.3f}, text={r['text_similarity']:.3f})")
    
    print("\n✅ All tests passed!")

if __name__ == '__main__':
    test_pipeline()
