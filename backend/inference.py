"""
Model inference service for generating embeddings from queries.
"""
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision import transforms
from transformers import AutoTokenizer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.model import MultimodalProductEncoder


class InferenceService:
    def __init__(self, model_path: str = None, bert_model_name: str = 'bert-base-uncased',
                 image_size: int = 224, max_length: int = 128, device: str = None, num_classes: int = None):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.image_size = image_size
        self.max_length = max_length
        
        # Load model
        self.model = MultimodalProductEncoder(bert_model_name=bert_model_name, num_classes=num_classes).to(self.device)
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                print(f"Loaded model weights from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model weights: {e}")
        self.model.eval()
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    
    @torch.no_grad()
    def encode_query(self, image_path: str, text: str) -> np.ndarray:
        """Generate embedding for image + text query."""
        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Tokenize text
        encoded = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embedding
        embedding = self.model(image_tensor, input_ids, attention_mask)
        return embedding.cpu().numpy()[0]
    
    def compute_similarities(self, query_embedding: np.ndarray, 
                           database_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between query and database."""
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        db_norm = database_embeddings / (np.linalg.norm(database_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(db_norm, query_norm)
        return similarities
    
    @torch.no_grad()
    def classify_image(self, image_path: str) -> tuple:
        """Classify image and return predicted label with confidence."""
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        logits = self.model.forward_classify(image_tensor)
        probs = F.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, predicted_class].item()
        
        return predicted_class, confidence
    
    def compute_text_similarity(self, query_text: str, database_texts: list) -> np.ndarray:
        """Compute text similarity between query and database descriptions."""
        # Encode query text
        query_encoded = self.tokenizer(
            query_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        with torch.no_grad():
            query_text_emb = self.model.text_encoder(
                input_ids=query_encoded['input_ids'].to(self.device),
                attention_mask=query_encoded['attention_mask'].to(self.device)
            ).pooler_output.cpu().numpy()[0]
        
        # Encode database texts
        db_text_embeddings = []
        for text in database_texts:
            encoded = self.tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            with torch.no_grad():
                text_emb = self.model.text_encoder(
                    input_ids=encoded['input_ids'].to(self.device),
                    attention_mask=encoded['attention_mask'].to(self.device)
                ).pooler_output.cpu().numpy()[0]
            db_text_embeddings.append(text_emb)
        
        db_text_embeddings = np.array(db_text_embeddings)
        
        # Compute cosine similarity
        query_norm = query_text_emb / (np.linalg.norm(query_text_emb) + 1e-8)
        db_norm = db_text_embeddings / (np.linalg.norm(db_text_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(db_norm, query_norm)
        return similarities
    
    def get_top_k(self, query_embedding: np.ndarray, database_embeddings: np.ndarray,
                  database_ids: list, k: int = 5) -> list:
        """Return top-k most similar products."""
        similarities = self.compute_similarities(query_embedding, database_embeddings)
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            results.append({
                'product_id': database_ids[idx],
                'similarity': float(similarities[idx])
            })
        return results
    
    def get_recommendations_with_reranking(self, image_path: str, query_text: str,
                                          database_embeddings: np.ndarray,
                                          database_ids: list, database_labels: list,
                                          database_texts: list, k: int = 5,
                                          image_weight: float = 0.6, text_weight: float = 0.4) -> tuple:
        """
        Three-stage pipeline: Classify → Filter by label → Rerank by image+text similarity.
        Returns: (predicted_label, confidence, top_k_results)
        """
        # Stage 1: Classify query image
        predicted_label, confidence = self.classify_image(image_path)
        
        # Stage 2: Filter candidates by predicted label
        label_indices = [i for i, label in enumerate(database_labels) if label == predicted_label]
        
        if len(label_indices) == 0:
            # No products with predicted label, return empty
            return predicted_label, confidence, []
        
        # Stage 3a: Compute image similarity for filtered candidates
        query_embedding = self.encode_query(image_path, query_text)
        filtered_embeddings = database_embeddings[label_indices]
        image_similarities = self.compute_similarities(query_embedding, filtered_embeddings)
        
        # Stage 3b: Compute text similarity for filtered candidates
        filtered_texts = [database_texts[i] for i in label_indices]
        text_similarities = self.compute_text_similarity(query_text, filtered_texts)
        
        # Stage 3c: Combined score (weighted sum)
        combined_scores = image_weight * image_similarities + text_weight * text_similarities
        
        # Get top-k
        top_k = min(k, len(label_indices))
        top_indices_in_filtered = np.argsort(combined_scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices_in_filtered:
            original_idx = label_indices[idx]
            results.append({
                'product_id': database_ids[original_idx],
                'similarity': float(combined_scores[idx]),
                'image_similarity': float(image_similarities[idx]),
                'text_similarity': float(text_similarities[idx])
            })
        
        return predicted_label, confidence, results
