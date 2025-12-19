"""
Script kiểm tra quy trình gợi ý sản phẩm dựa trên phân loại (Classification-based Recommendation).
Mục đích: Xác minh tính đúng đắn của việc kết hợp Phân loại -> Lọc -> Tính tương đồng Đa phương thức.
"""
import sys
import os

# Thêm đường dẫn gốc của project vào hệ thống để có thể import các module từ thư mục backend
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inference import InferenceService
import torch
import pandas as pd
import numpy as np

def test_pipeline():
    print("Đang kiểm tra quy trình gợi ý sản phẩm (Pipeline)...")
    
    # 1. Kiểm tra sự tồn tại của các tệp tin quan trọng
    embedding_file = 'artifacts/embedding_db.pt'
    csv_file = 'data_clothing/images.csv'
    
    if not os.path.exists(embedding_file):
        print(f"Lỗi: Không tìm thấy {embedding_file}. Hãy chạy quá trình huấn luyện trước.")
        return
    
    if not os.path.exists(csv_file):
        print(f"Lỗi: Không tìm thấy {csv_file}.")
        return
    
    # 2. Tải dữ liệu vector và metadata
    print("Đang tải dữ liệu vector và metadata...")
    blob = torch.load(embedding_file, weights_only=False)
    embeddings = blob['embeddings'].numpy()
    ids = blob['ids']
    labels = blob['labels']
    
    df = pd.read_csv(csv_file)
    print(f"Đã tải {len(embeddings)} vector và {len(df)} sản phẩm từ CSV.")
    
    # 3. Khởi tạo dịch vụ Inference với trọng số mô hình đã huấn luyện
    num_classes = len(np.unique(labels))
    model_weights = 'artifacts/model_weights.pt'
    inference_service = InferenceService(
        model_path=model_weights if os.path.exists(model_weights) else None,
        num_classes=num_classes
    )
    print(f"Đã khởi tạo InferenceService với {num_classes} lớp sản phẩm.")
    
    # 4. Chuẩn bị dữ liệu kiểm thử (Lấy một mẫu ngẫu nhiên từ nhãn 'T-Shirt')
    test_image = df[df['label'] == 'T-Shirt'].iloc[0]
    test_image_path = os.path.join('data_clothing/images_compressed', test_image['image_path'])
    
    if not os.path.exists(test_image_path):
        print(f"Cảnh báo: Không tìm thấy ảnh kiểm thử tại {test_image_path}")
        return
    
    # --- TEST 1: KIỂM TRA PHÂN LOẠI HÌNH ẢNH ---
    print(f"\nKiểm tra 1: Phân loại (Classification)")
    print(f"Nhãn thực tế (Ground truth): {test_image['label']} (id: {test_image['prdtypecode']})")
    
    predicted_label, confidence = inference_service.classify_image(test_image_path)
    print(f"Nhãn dự đoán (ID): {predicted_label}, Độ tin cậy: {confidence:.3f}")
    
    # --- TEST 2: KIỂM TRA ĐỘ TƯƠNG ĐỒNG VĂN BẢN ---
    print(f"\nKiểm tra 2: Độ tương đồng văn bản (Text Similarity)")
    query_text = "casual summer t-shirt"
    sample_texts = df['auto_description'].fillna('').head(10).tolist()
    
    text_sims = inference_service.compute_text_similarity(query_text, sample_texts)
    print(f"Truy vấn: '{query_text}'")
    print(f"Độ tương đồng 5 mẫu đầu tiên: {text_sims[:5]}")
    
    # --- TEST 3: KIỂM TRA TOÀN BỘ QUY TRÌNH (FULL PIPELINE) ---
    # Quy trình bao gồm: Dự đoán loại sản phẩm -> Chỉ tìm kiếm trong loại đó -> Rerank theo ảnh + text
    print(f"\nKiểm tra 3: Quy trình gợi ý đầy đủ (Full Recommendation Pipeline)")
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
    
    

    print(f"Kết quả phân loại: Nhãn {predicted_label}, Độ tin cậy {confidence:.3f}")
    print(f"Top 5 sản phẩm gợi ý:")
    for i, r in enumerate(results):
        # Lấy thông tin từ CSV dựa trên product_id tìm được
        product = df[df.index.astype(str) == str(r['product_id'])].iloc[0]
        print(f"  {i+1}. {product['label']}: Tổng điểm={r['similarity']:.3f} "
              f"(Ảnh={r['image_similarity']:.3f}, Văn bản={r['text_similarity']:.3f})")
    
    print("\n✅ Tất cả các bài kiểm tra đã hoàn tất!")

if __name__ == '__main__':
    test_pipeline()