# Quick Start Guide 🚀

Get the clothing recommendation system running in **3 simple steps**!

## Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd CV
```

## Step 2: Verify Required Files

Make sure these files exist (they should be included in the repo):

```bash
ls -lh artifacts/embedding_db.pt          # Should show ~20MB
ls -lh artifacts/model_weights.pt         # Should show ~521MB
ls -lh data_clothing/images.csv           # Should show ~1.2MB
ls data_clothing/images_compressed/ | wc -l  # Should show 5,762 images
```

If any files are missing, see [DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md) for download instructions.

## Step 3: Start the Application

```bash
# If using Docker Compose v2 (recommended)
docker compose up --build

# If using older docker-compose
docker-compose up --build
```

**That's it!** Wait for the containers to start (~2-3 minutes for first build).

## Access the Application

Once you see these messages:
```
recommender_api | INFO:     Application startup complete.
recommender_frontend | /docker-entrypoint.sh: ... Launching ...
```

Open your browser to:

### 🌐 http://localhost:3000

## Using the System

1. **Upload an Image**: Drag and drop a clothing photo or click to browse
2. **Add Description** (optional): Type what you're looking for (e.g., "casual cotton t-shirt")
3. **Set Top K**: Choose how many recommendations to show (default: 10)
4. **Click Search**: Wait ~7-8 seconds for results

You'll see:
- Predicted clothing category with confidence
- Top similar products with images
- Similarity scores (image + text)

## Testing the API Directly

```bash
# Health check
curl http://localhost:8000/health

# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -F "image=@/path/to/your/shirt.jpg" \
  -F "text=casual t-shirt" \
  -F "top_k=5"
```

## Stopping the Application

Press `Ctrl+C` in the terminal, or run:

```bash
docker compose down
```

## Troubleshooting

### Port already in use?
```bash
# Edit docker-compose.yml and change ports:
ports:
  - "8001:8000"  # API (instead of 8000:8000)
  - "3001:80"    # Frontend (instead of 3000:80)
```

### Permission denied (Docker)?
```bash
# Add sudo (Linux) or start Docker Desktop (Mac/Windows)
sudo docker compose up --build
```

### Out of memory?
Increase Docker's memory limit to at least 4GB:
- **Docker Desktop**: Settings → Resources → Memory → 4GB+
- **Linux**: Edit `/etc/docker/daemon.json`

### Containers not starting?
```bash
# Check logs
docker compose logs api
docker compose logs frontend

# Rebuild from scratch
docker compose down
docker compose build --no-cache
docker compose up
```

## Next Steps

- 📖 Read [README.md](README.md) for full project documentation
- 🐳 See [DOCKER_QUICKSTART.md](DOCKER_QUICKSTART.md) for detailed Docker instructions
- 🔧 Check [API.md](API.md) for API documentation
- 🎓 View [reports/final_report.md](reports/final_report.md) for technical details

## System Requirements

- **Docker**: 20.10+ with Docker Compose v2
- **RAM**: 4GB minimum
- **Disk**: 10GB free space
- **OS**: Linux, macOS, or Windows with WSL2

---

**Happy recommending! 🎉**

Questions? Open an issue on GitHub.
