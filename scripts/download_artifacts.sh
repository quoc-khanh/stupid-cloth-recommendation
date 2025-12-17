#!/bin/bash
# Download pre-trained model artifacts and dataset
# Run this script before starting the Docker containers

set -e

echo "=========================================="
echo "Clothing Recommendation System - Artifact Downloader"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if running from project root
if [ ! -f "docker-compose.yml" ]; then
    echo -e "${RED}Error: Please run this script from the project root directory${NC}"
    exit 1
fi

echo "This script will download:"
echo "  - Model weights (~521MB)"
echo "  - Product embeddings (~20MB)"
echo "  - Dataset metadata (~1.2MB)"
echo "  - Product images (~166MB, 5,762 images)"
echo ""
echo -e "${YELLOW}Total download size: ~708MB${NC}"
echo ""

# Function to download file
download_file() {
    local url=$1
    local output=$2
    local description=$3
    
    echo -e "${GREEN}Downloading: ${description}${NC}"
    echo "URL: ${url}"
    echo "Output: ${output}"
    
    # Create directory if it doesn't exist
    mkdir -p "$(dirname "$output")"
    
    # Download with progress bar
    if command -v wget &> /dev/null; then
        wget -O "$output" "$url"
    elif command -v curl &> /dev/null; then
        curl -L -o "$output" "$url"
    else
        echo -e "${RED}Error: Neither wget nor curl is installed${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}✓ Downloaded: ${description}${NC}"
    echo ""
}

echo "=========================================="
echo "Step 1: Download Model Artifacts"
echo "=========================================="
echo ""

BASE_URL="https://github.com/quoc-khanh/stupid-cloth-recommendation/releases/download/v1"

download_file \
    "${BASE_URL}/model_weights.pt" \
    "artifacts/model_weights.pt" \
    "Model Weights (521MB)"

download_file \
    "${BASE_URL}/embedding_db.pt" \
    "artifacts/embedding_db.pt" \
    "Product Embeddings (20MB)"

echo "=========================================="
echo "Step 2: Download Dataset Files"
echo "=========================================="
echo ""

download_file \
    "${BASE_URL}/images.csv" \
    "data_clothing/images.csv" \
    "Product Metadata (1.2MB)"

download_file \
    "${BASE_URL}/images_descriptions.csv" \
    "data_clothing/images_descriptions.csv" \
    "Image Descriptions"

download_file \
    "${BASE_URL}/images_compressed.zip" \
    "data_clothing/images_compressed.zip" \
    "Product Images Archive (166MB)"

echo "=========================================="
echo "Step 3: Extract Images"
echo "=========================================="
echo ""

if [ -f "data_clothing/images_compressed.zip" ]; then
    echo -e "${GREEN}Extracting images...${NC}"
    unzip -q "data_clothing/images_compressed.zip" -d "data_clothing/"
    echo -e "${GREEN}✓ Images extracted to data_clothing/images_compressed/${NC}"
    echo ""
else
    echo -e "${RED}✗ images_compressed.zip not found${NC}"
    echo ""
fi

# Check if files exist
echo "=========================================="
echo "Checking Downloaded Files"
echo "=========================================="
echo ""

FILES_MISSING=0

check_file() {
    local file=$1
    local description=$2
    
    if [ -f "$file" ]; then
        local size=$(du -h "$file" | cut -f1)
        echo -e "${GREEN}✓ Found: ${description} (${size})${NC}"
    else
        echo -e "${RED}✗ Missing: ${description}${NC}"
        echo "  Expected at: ${file}"
        FILES_MISSING=$((FILES_MISSING + 1))
    fi
}

check_dir() {
    local dir=$1
    local description=$2
    
    if [ -d "$dir" ]; then
        local count=$(ls -1 "$dir" | wc -l)
        echo -e "${GREEN}✓ Found: ${description} (${count} files)${NC}"
    else
        echo -e "${RED}✗ Missing: ${description}${NC}"
        echo "  Expected at: ${dir}"
        FILES_MISSING=$((FILES_MISSING + 1))
    fi
}

check_file "artifacts/model_weights.pt" "Model Weights"
check_file "artifacts/embedding_db.pt" "Product Embeddings"
check_file "data_clothing/images.csv" "Dataset Metadata"
check_dir "data_clothing/images_compressed" "Product Images"

echo ""

if [ $FILES_MISSING -eq 0 ]; then
    echo -e "${GREEN}=========================================="
    echo "✓ All files present!"
    echo "==========================================${NC}"
    echo ""
    echo "You can now start the system:"
    echo "  docker compose up --build"
    echo ""
else
    echo -e "${RED}=========================================="
    echo "⚠ ${FILES_MISSING} file(s) missing"
    echo "==========================================${NC}"
    echo ""
    echo "Please download the missing files before running Docker."
    echo "See README.md for download instructions."
    echo ""
    exit 1
fi
