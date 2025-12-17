# Multimodal Product Recommendation System

## Abstract
We present a multimodal recommender that fuses visual and textual product information to produce discriminative embeddings for retrieval. The system combines a ResNet-50 vision encoder with a BERT text encoder and is trained using triplet margin loss. We evaluate via a recall@10 proxy and show qualitative recommendations.

## Introduction
Recommender systems in e-commerce benefit from product images and descriptions. We propose a retrieval-based approach leveraging pretrained backbones.

## Related Work
- Content-based recommendation
- Metric learning with triplet loss
- Multimodal fusion in vision-language models

## Dataset
CSV files provide product metadata and IDs; images are organized under `images/images/(image_train|image_test)`. We merge labels for train, sample, and filter missing images.

## Method
- Vision: ResNet-50 pretrained on ImageNet (frozen)
- Text: BERT-base uncased (fine-tuned)
- Fusion: Concatenate pooled features, MLP projection to 512-d, L2 normalize
- Loss: TripletMarginLoss with simple in-batch mining

## Training
Batch size 64, learning rate 1e-4, epochs 5, margin 0.5. Optimizer Adam. We sample 20% of train for speed.

## Evaluation
Compute pairwise cosine similarities and recall@10 based on presence of at least one product of same label within top-K. Provide qualitative examples.

## Results
- Recall@10: reported by script; varies with sampling and data quality
- Qualitative: top-5 nearest neighbors show semantic alignment in many cases

## Discussion
Limitations include simple mining strategy and basic fusion. Future work: hard-negative mining, better fusion (attention), larger text context, and video modality extension.

## Conclusion
A clear, modular system suitable for presentation and viva. Source code is documented and ready for reproduction.

## Reproducibility
- `requirements.txt`
- CLI scripts
- Deterministic sampling via fixed seeds

## Acknowledgements
Pretrained models from torchvision and HuggingFace.
