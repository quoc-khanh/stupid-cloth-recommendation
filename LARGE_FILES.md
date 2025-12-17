# Large Files - Hosting Instructions

## Files Excluded from Git

The following large files are excluded from the Git repository to keep it lightweight:

### Model Artifacts (~541MB)
- `artifacts/model_weights.pt` (521MB) - Trained ResNet50+BERT model
- `artifacts/embedding_db.pt` (20MB) - Pre-computed product embeddings

### Dataset (~167MB)
- `data_clothing/images_compressed/` (166MB) - 5,762 product images
- `data_clothing/images.csv` (1.2MB) - Product metadata
- `data_clothing/images_descriptions.csv` (original annotations)

**Total excluded size: ~708MB**

---

## Hosting Options

### Option 1: GitHub Releases (Recommended)

**Pros:** Free, integrated with repo, good for project downloads
**Cons:** 2GB storage limit per release

**Steps:**
1. Create a release on GitHub
2. Upload the files as release assets
3. Update README.md with download links

```bash
# Download commands (verified working):
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/model_weights.pt -P artifacts/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/embedding_db.pt -P artifacts/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images.csv -P data_clothing/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images_compressed.zip -P data_clothing/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images_descriptions.csv -P data_clothing/

# Extract images
unzip data_clothing/images_compressed.zip -d data_clothing/
```

### Option 2: Google Drive

**Pros:** 15GB free storage, easy to use
**Cons:** Requires manual download or gdown library

**Steps:**
1. Upload files to Google Drive
2. Share with "Anyone with the link"
3. Get shareable links
4. Add to README.md

```bash
# Users need gdown:
pip install gdown
gdown "https://drive.google.com/uc?id=YOUR_FILE_ID" -O artifacts/model_weights.pt
```

### Option 3: Hugging Face Hub

**Pros:** ML-focused, unlimited free storage for public repos, versioning
**Cons:** Requires Hugging Face account

**Steps:**
1. Create a repository on huggingface.co
2. Upload files using `huggingface-cli`
3. Users download with `huggingface-hub` library

```bash
pip install huggingface-hub
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='your-username/clothing-recommender', filename='model_weights.pt', local_dir='artifacts')"
```

### Option 4: Git LFS (if GitHub plan allows)

**Pros:** Integrated with Git workflow
**Cons:** Limited free storage (1GB), costs $5/month for 50GB

**Steps:**
```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "artifacts/*.pt"
git lfs track "data_clothing/images_compressed/*.jpg"

# Commit and push
git add .gitattributes
git commit -m "Configure Git LFS"
git add artifacts/ data_clothing/
git commit -m "Add model artifacts and dataset"
git push
```

---

## Recommended Approach for This Project

**GitHub Releases v1 is now active** with all model artifacts (~708MB total):

✅ **Release v1 includes:**
   - `model_weights.pt` (521MB) - Trained ResNet50+BERT model
   - `embedding_db.pt` (20MB) - Pre-computed embeddings
   - `images.csv` (1.2MB) - Product metadata
   - `images_compressed.zip` (166MB) - 5,762 product images
   - `images_descriptions.csv` - Original annotations

**Download URL:** https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/tag/v1

**Quick setup:**
```bash
# Download all files
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/model_weights.pt -P artifacts/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/embedding_db.pt -P artifacts/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images.csv -P data_clothing/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images_compressed.zip -P data_clothing/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1/images_descriptions.csv -P data_clothing/
unzip data_clothing/images_compressed.zip -d data_clothing/

# Or use the automated script
bash scripts/download_artifacts.sh
```

---

## Current Status

✅ Files are excluded from Git via `.gitignore`
✅ Download script created: `scripts/download_artifacts.sh`
✅ **Files uploaded to GitHub Release v1**
✅ Download URLs are active and working

---

## For Collaborators

If you have the project locally with all files:

1. **Zip the artifacts:**
```bash
cd /home/tran-dam-quoc-khanh/Documents/CV
tar -czf artifacts.tar.gz artifacts/
tar -czf images_compressed.tar.gz data_clothing/images_compressed/
```

2. **✅ Uploaded to GitHub Releases v1:**
   - URL: https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/tag/v1
   - Tag: v1
   - Files: model_weights.pt, embedding_db.pt, images.csv, images_compressed.zip, images_descriptions.csv
   - Total: ~708MB

3. **Test the workflow:**
```bash
rm -rf artifacts/ data_clothing/images_compressed/
bash scripts/download_artifacts.sh
docker compose up --build
```
