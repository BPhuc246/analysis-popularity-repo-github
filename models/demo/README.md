# Demo dự đoán độ phổ biến

Chạy từ thư mục gốc `models/` (sau khi đã chạy `scripts/run_pipeline.py`):

```bash
pip install -r requirements.txt
streamlit run demo/app.py
```

Ứng dụng dùng `saved_model/github_popularity_model.joblib` và `saved_model/model_config.json`.
Ngưỡng Thấp/Trung bình/Cao lấy từ tập Train (tertile của Popularity Score).
