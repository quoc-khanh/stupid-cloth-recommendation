# Description Filtering Feature

## Overview
The recommendation system now filters results to **only return items with proper descriptions**, ensuring users always get meaningful product information.

## Problem
- Dataset contains **5,403 total items**
- Only **884 items (16.4%)** have proper descriptions
- Previously, search results could include items without descriptions, providing poor user experience

## Solution

### Backend Changes (`backend/inference.py`)
- Added `has_description` parameter to track which items have descriptions
- Added `search_pool_size` parameter (default: 30) to search through more candidates
- Filter logic: Search → Find top 30 candidates → Filter for descriptions → Return top K with descriptions

### API Changes (`backend/main.py`)
- Added `has_description_cache` to track description availability at startup
- Logs: `Phát hiện 884/5403 sản phẩm có mô tả` (Detected 884/5403 products with descriptions)
- New endpoint parameter: `search_pool_size` (default: 30, range: 10-50)

### Frontend Changes (`frontend/index.html`)
- Added "Search Pool Size" input field
- Default: Search through 30 candidates before filtering
- Users can adjust from 10-50 to balance quality vs quantity

## How It Works

1. **User uploads image** → Model classifies item (e.g., "T-Shirt")
2. **System searches** through `search_pool_size` candidates (default: 30) in that category
3. **Filters** to only items with `auto_description` field populated
4. **Returns** top `top_k` results (default: 5) with descriptions

## Example Request

```bash
curl -X POST http://localhost:8000/recommend \
  -F "image=@my_image.jpg" \
  -F "text=red shirt with stripes" \
  -F "top_k=5" \
  -F "search_pool_size=30"
```

## Statistics

- **Total items**: 5,403
- **Items with descriptions**: 884 (16.4%)
- **Search pool size**: 30 (configurable 10-50)
- **Results returned**: Up to 5 (configurable 1-20)

## Benefits

✅ **Guaranteed quality**: All results have proper descriptions  
✅ **Better user experience**: Users get meaningful product information  
✅ **Flexible search**: Adjust pool size to find more options  
✅ **Smart filtering**: Automatic detection of description availability

## Testing

Access the system at `http://localhost:3000` and:
1. Upload a clothing image
2. Adjust "Number of Results" (how many you want back)
3. Adjust "Search Pool Size" (how many to search through)
4. All results will have descriptions available

## Future Improvements

- [ ] Generate descriptions for remaining 4,519 items using the `des.ipynb` notebook
- [ ] Add description quality scoring
- [ ] Allow fallback to items without descriptions if not enough found
