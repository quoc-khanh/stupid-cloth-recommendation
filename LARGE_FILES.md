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
# Example download commands in README:
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1.0/model_weights.pt -P artifacts/
wget https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1.0/embedding_db.pt -P artifacts/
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

**Use GitHub Releases** for the model artifacts since they're ~700MB total:

1. **Create Release v1.0:**
   - `model_weights.pt` (521MB)
   - `embedding_db.pt` (20MB)
   - `images.csv` (1.2MB)
   - `images_compressed.zip` (166MB) - Zip the images folder

2. **Update README.md** with download instructions

3. **Users run:** `bash scripts/download_artifacts.sh` (after updating the script with URLs)

---

## Current Status

✅ Files are excluded from Git via `.gitignore`
✅ Download script created: `scripts/download_artifacts.sh`
⏳ **TODO:** Upload files to hosting platform and update download script

---

## For Collaborators

If you have the project locally with all files:

1. **Zip the artifacts:**
```bash
cd /home/tran-dam-quoc-khanh/Documents/CV
tar -czf artifacts.tar.gz artifacts/
tar -czf images_compressed.tar.gz data_clothing/images_compressed/
```

2. **Upload to GitHub Releases:**
   - Go to: https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/new
   - Tag: v1.0
   - Title: "Model Artifacts and Dataset"
   - Description: "Pre-trained model weights and clothing dataset"
   - Attach: artifacts.tar.gz, images_compressed.tar.gz, data_clothing/images.csv

3. **Update download script** with release URLs

4. **Test the workflow:**
```bash
rm -rf artifacts/ data_clothing/images_compressed/
bash scripts/download_artifacts.sh
docker compose up --build
```
