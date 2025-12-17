# API Documentation

## Base URL
```
http://localhost:8000
```

## Authentication
Currently no authentication required. For production, implement JWT tokens.

---

## Endpoints

### 1. Root Endpoint
**GET** `/`

Returns API information.

**Response:**
```json
{
  "message": "Product Recommender API",
  "version": "1.0.0"
}
```

---

### 2. Health Check
**GET** `/health`

Check if API and embeddings are loaded.

**Response:**
```json
{
  "status": "healthy",
  "embeddings_loaded": 98728
}
```

---

### 3. System Statistics
**GET** `/stats`

Get system statistics.

**Response:**
```json
{
  "total_products": 98728,
  "embedding_dimension": 512
}
```

---

### 4. Get Recommendations
**POST** `/recommend`

Upload an image and text to get product recommendations.

**Parameters:**
- `image` (file, required): Product image (JPG, PNG, or GIF)
- `text` (string, optional): Product description
- `top_k` (integer, optional): Number of recommendations (default: 5, max: 20)

**Request (multipart/form-data):**
```bash
curl -X POST http://localhost:8000/recommend \
  -F "image=@/path/to/product.jpg" \
  -F "text=red running shoes" \
  -F "top_k=5"
```

**Response:**
```json
{
  "query_time": 0.243,
  "results": [
    {
      "product_id": "1711734527",
      "image_id": "52147",
      "designation": "Nike Air Max Running Shoes",
      "description": "Comfortable running shoes with air cushioning",
      "product_type_code": 2905,
      "image_path": "image_52147_product_1711734527.jpg",
      "similarity": 0.9876
    },
    {
      "product_id": "4200885081",
      "image_id": "89234",
      "designation": "Adidas Ultraboost Sneakers",
      "description": "High-performance running sneakers",
      "product_type_code": 60,
      "image_path": "image_89234_product_4200885081.jpg",
      "similarity": 0.9745
    }
  ]
}
```

**Error Response (400):**
```json
{
  "detail": "No image provided"
}
```

**Error Response (500):**
```json
{
  "detail": "Error processing request: ..."
}
```

---

### 5. Get Product Details
**GET** `/product/{product_id}`

Get detailed information about a specific product.

**Parameters:**
- `product_id` (string, path): Product ID

**Request:**
```bash
curl http://localhost:8000/product/1711734527
```

**Response:**
```json
{
  "product_id": "1711734527",
  "image_id": "52147",
  "designation": "Nike Air Max Running Shoes",
  "description": "Comfortable running shoes with air cushioning",
  "product_type_code": 2905,
  "image_path": "image_52147_product_1711734527.jpg"
}
```

**Error Response (404):**
```json
{
  "detail": "Product not found"
}
```

---

## Response Models

### RecommendationResponse
```typescript
{
  query_time: number,      // Query execution time in seconds
  results: Product[]       // Array of recommended products
}
```

### Product
```typescript
{
  product_id: string,           // Unique product identifier
  image_id: string,             // Image identifier
  designation: string,          // Product title/name
  description: string,          // Product description
  product_type_code: number,    // Product category code (-1 for test set)
  image_path: string,           // Relative image path
  similarity?: number           // Similarity score (0-1, only in recommendations)
}
```

---

## Error Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (missing parameters) |
| 404 | Not Found (product doesn't exist) |
| 500 | Internal Server Error |

---

## Rate Limiting
Currently no rate limiting. For production:
- Implement per-IP rate limiting (e.g., 100 requests/minute)
- Use Redis for distributed rate limiting
- Return 429 status for exceeded limits

---

## CORS Configuration
Currently allows all origins (`*`). For production:
```python
allow_origins=["https://yourdomain.com"]
```

---

## Examples

### Python
```python
import requests

# Upload image and get recommendations
with open('product.jpg', 'rb') as f:
    files = {'image': f}
    data = {'text': 'red shoes', 'top_k': 5}
    response = requests.post('http://localhost:8000/recommend', files=files, data=data)
    results = response.json()

print(f"Query took {results['query_time']:.3f}s")
for product in results['results']:
    print(f"- {product['designation']} (similarity: {product['similarity']:.2%})")
```

### JavaScript (Browser)
```javascript
async function searchProducts(imageFile, text, topK = 5) {
  const formData = new FormData();
  formData.append('image', imageFile);
  formData.append('text', text);
  formData.append('top_k', topK);

  const response = await fetch('http://localhost:8000/recommend', {
    method: 'POST',
    body: formData
  });

  const data = await response.json();
  return data;
}

// Usage
const fileInput = document.getElementById('imageInput');
const results = await searchProducts(fileInput.files[0], 'red shoes', 5);
console.log('Results:', results);
```

### cURL
```bash
# Basic recommendation
curl -X POST http://localhost:8000/recommend \
  -F "image=@product.jpg" \
  -F "text=shoes" \
  -F "top_k=10"

# Get product details
curl http://localhost:8000/product/1711734527

# Health check
curl http://localhost:8000/health

# Stats
curl http://localhost:8000/stats
```

---

## Interactive Documentation

Visit **http://localhost:8000/docs** for interactive Swagger UI where you can:
- Test all endpoints
- View request/response schemas
- Try out requests directly in browser

Alternative ReDoc documentation: **http://localhost:8000/redoc**

---

## Performance Tips

### Client-Side
1. **Compress images** before upload (max 2MB)
2. **Batch requests** if querying multiple images
3. **Cache results** to avoid duplicate queries
4. **Implement debouncing** for real-time search

### Server-Side
1. **Use GPU** for faster inference (auto-detected)
2. **Increase workers**: `uvicorn --workers 4`
3. **Enable caching**: Add Redis for frequently accessed products
4. **Connection pooling**: Already configured (10 connections)

---

## Monitoring

### Query Logs
All queries are logged to the `query_logs` table:
```sql
SELECT 
  query_text,
  query_time,
  created_at
FROM query_logs
ORDER BY created_at DESC
LIMIT 10;
```

### Performance Metrics
```sql
SELECT 
  AVG(query_time) as avg_time,
  MIN(query_time) as min_time,
  MAX(query_time) as max_time,
  COUNT(*) as total_queries
FROM query_logs;
```

---

## Troubleshooting

### Slow Responses
- Check database connection pool
- Verify embeddings are cached (`/health`)
- Monitor database query performance
- Check system resources (CPU/RAM)

### Empty Results
- Verify product exists in database
- Check embedding quality
- Ensure images are preprocessed correctly
- Review similarity threshold

### CORS Errors
- Update `allow_origins` in `backend/main.py`
- Verify API_URL in frontend
- Check browser console for details

---

## Security Considerations

### Current Setup (Development)
- ⚠️ No authentication
- ⚠️ CORS allows all origins
- ⚠️ No rate limiting
- ⚠️ Default database credentials

### Production Recommendations
1. **Add authentication**: JWT tokens or API keys
2. **Restrict CORS**: Whitelist specific domains
3. **Implement rate limiting**: Prevent abuse
4. **Use HTTPS**: SSL/TLS certificates
5. **Validate input**: Sanitize text and limit file sizes
6. **Change credentials**: Use strong passwords
7. **Add monitoring**: Track suspicious activity

---

## Version History

### v1.0.0 (Current)
- Initial release
- Basic recommendation endpoint
- PostgreSQL integration
- Embedding cache
- Query logging

### Future Versions
- v1.1.0: Authentication & authorization
- v1.2.0: Advanced filtering and sorting
- v1.3.0: User profiles and personalization
- v2.0.0: Video modality support

---

## Support

- **Documentation**: See README.md, SETUP.md, DEPLOYMENT.md
- **Issues**: Check logs with `docker-compose logs api`
- **API Docs**: http://localhost:8000/docs
- **Database**: Connect via `psql -U postgres -d product_recommender`
