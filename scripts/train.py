#!/usr/bin/env python3
"""CLI to train the multimodal recommender and export embeddings."""
import os
import argparse
import torch
import pandas as pd
from src.dataset import get_dataloaders
from src.model import MultimodalProductEncoder
from src.training import train_one_epoch, get_all_embeddings, build_optimizer, build_triplet_loss, simple_recall_at_k, evaluate_classification


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default='/home/tran-dam-quoc-khanh/Documents/CV/data_clothing')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--final_dim', type=int, default=512)
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--bert_model', type=str, default='bert-base-uncased')
    p.add_argument('--margin', type=float, default=0.5)
    p.add_argument('--out_dir', type=str, default='artifacts')
    p.add_argument('--use_classification', action='store_true', help='Enable multi-task learning with classification')
    p.add_argument('--class_weight', type=float, default=0.5, help='Weight for classification loss')
    p.add_argument('--early_stopping_patience', type=int, default=5, help='Early stopping patience (epochs)')
    p.add_argument('--early_stopping_delta', type=float, default=0.001, help='Minimum improvement for early stopping')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    print(f"Data root: {args.data_root}")

    # Check if using clothing dataset or original
    if 'clothing' in args.data_root:
        # Clothing dataset format
        csv_file = os.path.join(args.data_root, 'images.csv')
        img_folder = os.path.join(args.data_root, 'images_compressed')
        
        # Get number of classes from dataset
        df = pd.read_csv(csv_file)
        num_classes = df['prdtypecode'].nunique()
        print(f"Detected {num_classes} clothing classes")
        
        train_dl, test_dl, all_dl, all_data = get_dataloaders(
            x_train_file=csv_file,
            y_train_file=None,  # Labels already in CSV
            x_test_file=csv_file,
            image_train_folder=img_folder,
            image_test_folder=img_folder,
            batch_size=args.batch_size,
            image_size=args.image_size,
            max_length=args.max_length,
            bert_model_name=args.bert_model,
            train_sample_frac=0.8  # Use 80% for training
        )
    else:
        # Original e-commerce dataset format
        num_classes = None
        x_train = os.path.join(args.data_root, 'X_train_update.csv')
        y_train = os.path.join(args.data_root, 'Y_train_CVw08PX.csv')
        x_test = os.path.join(args.data_root, 'X_test_update.csv')
        img_train = os.path.join(args.data_root, 'images/images/image_train')
        img_test = os.path.join(args.data_root, 'images/images/image_test')

        train_dl, test_dl, all_dl, all_data = get_dataloaders(
            x_train_file=x_train,
            y_train_file=y_train,
            x_test_file=x_test,
            image_train_folder=img_train,
            image_test_folder=img_test,
            batch_size=args.batch_size,
            image_size=args.image_size,
            max_length=args.max_length,
            bert_model_name=args.bert_model,
            train_sample_frac=0.2
        )

    # Initialize model with classification if enabled
    model = MultimodalProductEncoder(
        bert_model_name=args.bert_model,
        final_feature_dim=args.final_dim,
        num_classes=num_classes if args.use_classification else None
    ).to(device)
    
    print(f"Model initialized with classification: {args.use_classification}")
    if args.use_classification:
        print(f"Number of classes: {num_classes}")

    criterion = build_triplet_loss(margin=args.margin)
    optimizer = build_optimizer(model, lr=args.lr)

    # Early stopping setup
    best_loss = float('inf')
    best_accuracy = 0.0
    patience_counter = 0
    best_model_state = None
    
    print(f"\nTraining with early stopping (patience={args.early_stopping_patience}, delta={args.early_stopping_delta})")
    print("=" * 80)

    for epoch in range(args.epochs):
        metrics = train_one_epoch(
            model, train_dl, optimizer, criterion, device,
            use_classification=args.use_classification,
            class_weight=args.class_weight
        )
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Total Loss: {metrics['total_loss']:.4f}")
        
        # Determine metric for early stopping
        if args.use_classification:
            print(f"  Triplet Loss: {metrics['triplet_loss']:.4f}")
            print(f"  Classification Loss: {metrics['classification_loss']:.4f}")
            
            # Evaluate classification accuracy
            train_acc = evaluate_classification(model, train_dl, device)
            test_acc = evaluate_classification(model, test_dl, device)
            print(f"  Train Accuracy: {train_acc:.4f}")
            print(f"  Test Accuracy: {test_acc:.4f}")
            
            # Use test accuracy for early stopping
            current_metric = test_acc
            improved = current_metric > (best_accuracy + args.early_stopping_delta)
            
            if improved:
                best_accuracy = current_metric
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"  ✓ New best accuracy: {best_accuracy:.4f}")
            else:
                patience_counter += 1
                print(f"  No improvement (patience: {patience_counter}/{args.early_stopping_patience})")
        else:
            # Use total loss for early stopping
            current_metric = metrics['total_loss']
            improved = current_metric < (best_loss - args.early_stopping_delta)
            
            if improved:
                best_loss = current_metric
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"  ✓ New best loss: {best_loss:.4f}")
            else:
                patience_counter += 1
                print(f"  No improvement (patience: {patience_counter}/{args.early_stopping_patience})")
        
        # Early stopping check
        if patience_counter >= args.early_stopping_patience:
            print(f"\n{'='*80}")
            print(f"Early stopping triggered at epoch {epoch+1}")
            print(f"Best metric: {best_accuracy if args.use_classification else best_loss:.4f}")
            print(f"{'='*80}\n")
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Restored best model weights")

    # Extract embeddings from all data
    emb, ids, labels = get_all_embeddings(model, all_dl, device)
    recall = simple_recall_at_k(emb, ids, labels, k=10, num_queries=100)
    print(f"\nFinal Recall@10 (>=1 relevant): {recall:.4f}")

    # Save model and embeddings
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Save embeddings
    torch.save({
        'embeddings': emb,
        'ids': ids,
        'labels': labels
    }, os.path.join(args.out_dir, 'embedding_db.pt'))
    print(f"Saved embeddings to {os.path.join(args.out_dir, 'embedding_db.pt')}")
    
    # Save model weights
    model_path = os.path.join(args.out_dir, 'model_weights.pt')
    torch.save(model.state_dict(), model_path)
    print(f"Saved model weights to {model_path}")


if __name__ == '__main__':
    main()
