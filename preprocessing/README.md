# GitHub Repository Popularity - v6

Project gồm hai thư mục chính:

- **`preprocessing/`** - bổ sung cột GitHub, làm sạch và chuẩn hóa dữ liệu.
- **`models/`** - xây dựng, huấn luyện, chọn mô hình và đánh giá.

`config.py`, `requirements.txt` và thư mục `data/` nằm ở gốc để cả hai thư mục dùng chung.

## 00. Cập nhật v6 - chuẩn hóa và biểu diễn đặc trưng (theo Hướng dẫn chuẩn hóa)

**File chức năng mới**

| File                             | Chức năng                                                                                                                                                                                                                                |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `preprocessing/parsing.py`       | Parse JSON list, chuyển TRUE/FALSE thành 0/1, ép kiểu số không làm mất lỗi (`coerce_numeric`), báo cáo chất lượng numeric: missing, inf, không phải số, âm, outlier IQR, độ lệch                                                         |
| `preprocessing/text_features.py` | Factory TF-IDF cho topics, languages, description và One-Hot cho primary_language, đúng tham số trong hướng dẫn                                                                                                                          |
| `preprocessing/eda_outputs.py`   | Xuất các file EDA theo tên trong hướng dẫn: `eda_numeric_*.csv` (raw, log1p, minmax, zscore, robust), `tfidf_*.npz`, `onehot_primary_language.npz`, `github_model_input_metadata.csv`, `preprocessing_manifest.json` (đánh dấu EDA-only) |
| `models/experiments.py`          | Thí nghiệm E0-E5 với cùng Train/CV folds, chọn scaler bằng CV (không dùng Holdout)                                                                                                                                                       |

**Thay đổi chính**

- `transformers.py` nhận các tùy chọn `scaler` (none/standard/robust/minmax), `log_counts`, `language` (multihot/tfidf), `use_description`.
- `log1p` không còn âm thầm đổi giá trị âm thành 0; giá trị âm gây lỗi để bạn kiểm tra dữ liệu.
- Mô hình cây không scale và không log; topics TF-IDF bị giới hạn ở `TREE_TOPICS_MAX_FEATURES = 300` để tránh chậm và tốn RAM.
- `FeatureSpec` có thêm `desc_col` và `lang_text_col`.

**Lệnh mới**

```bash
python clean_data.py                         # tạo feature + file EDA
python models/train_select.py --run-experiments            # chỉ chạy E0-E5 (CV trên Train)
python models/train_select.py --scaler robust --language tfidf --description
```

**Lưu ý thực nghiệm:** kết quả E0-E5 và file EDA chỉ được tạo trên dữ liệu thật sau khi `clean_data.py` chạy. Trên dữ liệu giả, E3 (MinMax) đạt CV R² cao nhất trong E1-E3 nhưng không có ý nghĩa thực tế.

## 0. Cập nhật v5 - nguyên nhân lệch giữa làm sạch và huấn luyện

| Triệu chứng                                                   | Nguyên nhân                                                         | Cách sửa                                                                                                                                       |
| ------------------------------------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `days_since_last_commit` toàn NaN                             | Script bổ sung không ghi cột `last_commit_date` vào checkpoint      | Đã thêm vào checkpoint. Checkpoint cũ được tự động lấy lại các repo `ok`                                                                       |
| `total_contributors_count` toàn NaN, sklearn cảnh báo lặp lại | Cột contributors tắt mặc định nhưng vẫn nằm trong danh sách feature | Bước làm sạch bỏ cột toàn NaN và ghi vào manifest. Huấn luyện không còn cảnh báo                                                               |
| Lỗi `np.nan is an invalid document` khi fit TF-IDF            | Chuỗi rỗng `topics_text` bị đọc lại thành NaN                       | Khôi phục kiểu chữ khi đọc bảng feature                                                                                                        |
| File checkpoint bị lỗi `Expected 5 fields` khi chạy tiếp      | Checkpoint cũ có header khác, dòng mới ghi thêm không khớp          | Tự chuyển checkpoint sang header mới trước khi ghi                                                                                             |
| Feature được tạo lại trong bước huấn luyện                    | Hai bước có thể lệch nhau (ví dụ snapshot thời gian)                | Feature tạo một lần trong `clean_data.py`. Huấn luyện chỉ đọc `github_features.csv` và `feature_manifest.json`, kiểm tra schema trước khi chạy |

**Cách chạy lại sau khi cập nhật:**

```bash
python preprocessing/enrich_github.py        # lấy lại last_commit_date cho các repo ok
python preprocessing/clean_data.py           # tạo github_features.csv và feature_manifest.json
python models/train_select.py
```

Lần chạy `enrich` đầu tiên sẽ gọi lại API cho các repo đã `ok`, vì checkpoint cũ thiếu `last_commit_date`.

## 1. Trạng thái - đọc trước khi chạy

| Hạng mục                                       | Tình trạng                                                                                                          |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Script bổ sung dữ liệu (`enrich_github.py`)    | Đã viết lại theo hướng chịu lỗi. Đã kiểm tra logic bằng client giả, **chưa gọi API thật** (sandbox không có token). |
| Làm sạch và chuẩn hóa (`clean_data.py`)        | Đã kiểm tra trên dữ liệu giả.                                                                                       |
| Huấn luyện và chọn mô hình (`train_select.py`) | Đã kiểm tra chạy end-to-end trên dữ liệu giả (quick mode).                                                          |
| Dataset 12.000 repo                            | **Không có** trong các file tải lên.                                                                                |
| Kết quả R² > 0.7 và MAE < 0.3                  | **Chưa có.** Chỉ có thể xác định khi chạy trên dữ liệu thật.                                                        |

Không mô hình nào đã được đo trên dữ liệu thật. Với kết quả thử nghiệm trước đó (CV R² khoảng 0.28), mục tiêu R² > 0.7 có thể không đạt. Code sẽ ghi rõ mô hình nào đạt hoặc không đạt.

Lưu ý về MAE: target nằm trong [0, 1], dự đoán hằng số đã cho MAE khoảng 0.25, nên ngưỡng MAE < 0.3 gần như luôn đạt và không phân biệt được các mô hình. Chỉ số có ý nghĩa phân biệt là R².

## 2. Cấu trúc

```
github_popularity_v4/
├── config.py                       # đường dẫn, seed, mục tiêu, nhóm cột (dùng chung)
├── requirements.txt
├── data/
│   ├── raw/                        # raw gốc, raw v2 (đặt raw 12k vào đây)
│   └── processed/                  # checkpoint, github_clean.csv, eda_report.csv
├── preprocessing/
│   ├── enrich_github.py            # bổ sung cột GitHub, chịu lỗi, song song
│   ├── clean_data.py               # làm sạch, tạo feature một lần, ghi manifest, EDA
│   ├── features.py                 # target popularity_v1, feature, FeatureSpec
│   ├── transformers.py             # Pipeline tiền xử lý: scaler, log1p, bin, one-hot, TF-IDF
│   ├── parsing.py                  # parse list, bool 0/1, báo cáo chất lượng numeric (MỚI v6)
│   ├── text_features.py            # TF-IDF / One-Hot factories (MỚI v6)
│   ├── eda_outputs.py              # xuất file EDA-only theo hướng dẫn (MỚI v6)
│   ├── make_sample_v2.py           # tạo file v2 mẫu
│   └── make_synthetic_v2.py        # dữ liệu giả để kiểm tra code (KHÔNG báo cáo)
├── models/
│   ├── candidates.py               # các mô hình ứng viên và lưới tham số (nhận FeatureSpec)
│   ├── experiments.py              # thí nghiệm E0-E5 (MỚI v6)
│   └── train_select.py             # đọc feature + manifest, kiểm tra schema, CV, chọn top-5
└── outputs/, figures/, saved_model/
```

## 3. Chạy

```bash
pip install -r requirements.txt

# Bước 1 - preprocessing
export GITHUB_TOKEN=github_pat_xxx          # PowerShell: $env:GITHUB_TOKEN='...'
python preprocessing/enrich_github.py --dry-run
python preprocessing/enrich_github.py --limit 50        # pilot
python preprocessing/enrich_github.py                   # toàn bộ; chạy lại nếu có repo lỗi
python preprocessing/clean_data.py                      # tạo github_features.csv + feature_manifest.json

# Bước 2 - models
python models/train_select.py                           # thêm --skip TabPFN nếu chưa tải được
```

## 4. Bổ sung dữ liệu: tăng tốc và xử lý lỗi

**Tốc độ**

- Gộp 25 repo vào một request GraphQL, đếm bằng `totalCount`. 12.000 repo cần khoảng 500 request.
- Chạy song song 3 batch. Khi rate limit thấp, các luồng cùng chờ đến lúc reset.
- Contributors (REST) mặc định tắt, bật bằng `--with-contributors`.

**Xử lý lỗi**

- **NOT_FOUND** (repo không tồn tại hoặc không truy cập được): đánh dấu `not_found` và bỏ qua vĩnh viễn ở các lần chạy sau.
- **Lỗi cả batch** (timeout, 5xx, lỗi truy vấn): chia đôi batch đệ quy để tìm đúng repo gây lỗi. Repo lỗi đơn lẻ được đánh dấu `error` và thử lại lần chạy sau.
- **Không dừng tiến trình**: lỗi của một batch không làm hỏng các batch khác. Checkpoint được ghi sau mỗi batch nên có thể chạy lại bất cứ lúc nào.

Đã kiểm tra bằng client giả: repo gây lỗi được cô lập, repo NOT_FOUND được đánh dấu, các repo còn lại vẫn đầy đủ.

Các con số tốc độ là ước lượng theo số request, chưa đo thời gian thực tế.

## 5. Làm sạch và chuẩn hóa theo slide

| Slide                                  | Áp dụng trong project                                                                                                                          |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Bai01 - kiểu dữ liệu, nhập/xuất        | Ép kiểu số và ngày khi đọc. Xuất `github_clean.csv`.                                                                                           |
| Bai02 - xử lý giá trị khuyết           | Loại NOT_FOUND và repo thiếu star/forks. Các feature khuyết được điền median/most_frequent **trong Pipeline**, fit trên train.                 |
| Bai02 - chuẩn hóa z-score              | Áp dụng trong Pipeline cho mô hình tuyến tính. Không dùng cho cây quyết định.                                                                  |
| Bai02 - chuyển số thành bin (linspace) | `LinspaceBinner` cho `repo_age_days` và `days_since_last_push` (5 bin đều).                                                                    |
| Bai02 - one-hot                        | `primary_language`, `license_key`. Languages dùng multi-hot. Topics dùng TF-IDF.                                                               |
| Bai05 - thống kê mô tả, IQR, Pearson   | `eda_report.csv`: khuyết, mô tả, số outlier IQR, tương quan với target. Cột `used_as_feature` đánh dấu star/forks không được dùng làm feature. |

Chuẩn hóa và điền khuyết nằm trong Pipeline thay vì áp dụng lên toàn bộ dataset trước khi chia. Cách này tránh rò rỉ thông tin từ test vào train.

## 6. Mô hình

| Mô hình          | Nguồn    | Ghi chú                                                                      |
| ---------------- | -------- | ---------------------------------------------------------------------------- | ------- | ------------------------------------ |
| Dummy Mean       | baseline | Không tham gia chọn mô hình                                                  |
| Simple Linear    | Slide 6  | Một biến số có                                                               | Pearson | lớn nhất với target, chọn trên train |
| Multiple Linear  | Slide 6  | Hồi quy tuyến tính đa biến, đầy đủ feature                                   |
| Polynomial Ridge | Slide 6  | Pipeline: z-score → PolynomialFeatures (bậc 1-3, trên `POLY_COLS`) → Ridge   |
| Ridge            | Slide 7  | Grid Search trên alpha = logspace(−3, 4)                                     |
| ElasticNet       | Bổ sung  | Grid Search trên alpha và l1_ratio                                           |
| ExtraTrees       | Bổ sung  | Tối ưu max_features, min_samples_leaf, max_depth                             |
| LightGBM         | Bổ sung  | Random Search                                                                |
| XGBoost          | Bổ sung  | Random Search                                                                |
| CatBoost         | Bổ sung  | Grid Search                                                                  |
| TabPFN           | Bổ sung  | Giới hạn 100 topic và ngưỡng ngôn ngữ để không vượt 500 feature. Không tune. |

Danh sách yêu cầu có "ElasticNet / Ridge" hai lần. Ridge đã có ở slide 7 nên mỗi mô hình được đưa vào một lần.

Quy trình chọn: holdout 20%, 5-fold CV trên train. Chọn mô hình theo CV R² và MAE. Mục tiêu: **CV R² > 0.7 và CV MAE < 0.3**. Trong các mô hình đạt mục tiêu, xếp theo `(1 − R²) + MAE`. Nếu không đủ 5 mô hình đạt, phần còn lại vẫn được chọn và ghi `meets_target = False`. Test chỉ được đánh giá một lần cho 5 mô hình đã chọn.

## 7. Đầu ra

- `data/processed/github_clean.csv`: dữ liệu đã làm sạch (chưa tạo feature)
- `data/processed/github_features.csv`: bảng feature và target dùng cho huấn luyện
- `data/processed/feature_manifest.json`: schema, snapshot thời gian, cột bị bỏ và lý do
- `data/processed/eda_report.csv`
- `outputs/cv_results_all_models.csv`: kết quả CV của tất cả mô hình.
- `outputs/selected_top5_models.csv`: 5 mô hình được chọn kèm metric holdout.
- `outputs/predictions_holdout_top5.csv`, `outputs/run_summary.json`
- `figures/top1_diagnostics.png`: actual vs predicted và residual cho mô hình xếp hạng 1.
- `saved_model/top{k}_{tên}.joblib`: Pipeline đầy đủ kèm danh sách feature.

## 8. Việc chưa làm

- Ablation theo nhóm feature.
- Đánh giá theo nhóm owner (tránh cùng owner xuất hiện ở cả train và test).
- Permutation importance và phân tích sai số theo decile.
- Chạy thật trên dataset 12.000 repo và ghi lại thời gian, số lỗi, kết quả.
