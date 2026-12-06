# GitHub Repository Popularity Prediction

Dự án Machine Learning dự đoán mức độ phổ biến (Popularity Score) của GitHub Repository từ metadata.
Theo kế hoạch "Training - Evaluation - Deployment & Demo". Chi tiết xem `HUONG_DAN_VA_REVIEW.docx`.

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Đặt dữ liệu

- `data/raw/github_repos_chua_chuan_hoa_raw.csv`
- `data/processed/chuyen_doi_pha_loai/minmax_github_repos_binned.csv`
- `data/processed/chuyen_doi_pha_loai/scale_github_repos_binned.csv`
- `data/processed/chuyen_doi_pha_loai/zscore_github_repos_binned.csv`

Dữ liệu không được đưa vào gói này. Hãy copy file thật vào đúng vị trí trên.

## Chạy

```bash
python -m pytest -q                       # 33 kiểm thử đơn vị / tích hợp
python scripts/run_pipeline.py            # kiểm tra dữ liệu, training, CV, tuning, test, lưu model, biểu đồ
python tools/build_notebooks.py           # (tuỳ chọn) sinh lại notebooks
streamlit run demo/app.py                 # demo dự đoán
```

Thời gian chạy `run_pipeline.py` phụ thuộc kích thước dữ liệu (Random Forest grid search là phần tốn nhất).

## Cấu trúc

| Đường dẫn                  | Vai trò                                                                             |
| -------------------------- | ----------------------------------------------------------------------------------- |
| `src/config.py`            | Toàn bộ tham số: đường dẫn, random_state, cột, danh sách feature, các cờ thử nghiệm |
| `src/data_validation.py`   | Kiểm tra raw và 3 phiên bản; suy luận phép scaling từ dữ liệu                       |
| `src/target.py`            | PopularityScore = (StarPercentile + ForkPercentile) / 2                             |
| `src/features.py`          | Tạo feature; whitelist cột + kiểm tra leakage                                       |
| `src/training.py`          | Ghép dữ liệu, chia Train/Test, ngưỡng phân nhóm                                     |
| `src/modeling.py`          | 5 mô hình, Pipeline tiền xử lý, không gian tham số                                  |
| `src/evaluation.py`        | CV, GridSearch, đánh giá Test, permutation importance                               |
| `src/visualization.py`     | 6 nhóm biểu đồ                                                                      |
| `src/packaging.py`         | Lưu/tải Pipeline (joblib), cấu hình JSON, requirements                              |
| `src/predict.py`           | `predict_repository(repo_data)`                                                     |
| `scripts/run_pipeline.py`  | Chạy toàn bộ quy trình headless                                                     |
| `notebooks/01-04`          | Notebook bàn giao, gọi các hàm trong `src/`                                         |
| `demo/app.py`              | Giao diện Streamlit                                                                 |
| `tools/synthetic_data.py`  | Dữ liệu TỔNG HỢP để kiểm thử code (không phải kết quả thực nghiệm)                  |
| `tools/build_notebooks.py` | Sinh notebook                                                                       |
| `tests/`                   | Kiểm thử: target, feature, leakage, pipeline, validation, predict                   |

## Nguyên tắc chống Data Leakage

1. Target lấy từ star/fork gốc; star/fork/bin và cột định danh không bao giờ vào X (kiểm tra bằng whitelist và `assert_no_leakage`).
2. Mọi bước fit (imputer, scaler, one-hot, TF-IDF, polynomial) nằm trong Pipeline, chỉ học từ Train hoặc fold train.
3. Test chỉ dùng để báo cáo, không dùng để chọn mô hình, feature hay tham số. Chọn theo CV R².
4. `updated_at` bị loại mặc định vì GitHub cập nhật trường này khi repo có hoạt động (có thể chứa thông tin của target).

## Lưu ý diễn giải

Popularity Score là mức phổ biến **tương đối tại thời điểm thu thập**, không phải dự báo số Stars hay tăng trưởng.
Permutation importance mô tả mức phụ thuộc của mô hình, không chứng minh quan hệ nhân quả.
