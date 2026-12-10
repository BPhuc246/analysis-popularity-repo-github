# Phân tích thăm dò và trực quan hóa dữ liệu GitHub Repositories (mức độ phổ biến)

Toàn bộ mã nguồn, dữ liệu và kết quả nằm trong thư mục `analysis/`. Không có notebook; mọi bước là script,
chạy lại được từ đầu và có log.

## 1. Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r analysis/requirements.txt
```

## 2. Đặt dữ liệu

| File                                  | Vị trí                     |
| ------------------------------------- | -------------------------- |
| `github_repos_chua_chuan_hoa_raw.csv` | `analysis/data/raw/`       |
| `minmax_github_repos_binned.csv`      | `analysis/data/processed/` |
| `scale_github_repos_binned.csv`       | `analysis/data/processed/` |
| `zscore_github_repos_binned.csv`      | `analysis/data/processed/` |

Dữ liệu không được đưa vào gói bàn giao.

## 3. Chạy

Từ thư mục chứa `analysis/`:

```bash
python -m pytest analysis/tests -q          # kiểm thử (không cần dữ liệu)
python analysis/00_run_all.py               # chạy 01 → 08 theo thứ tự, dừng ngay nếu lỗi
streamlit run analysis/08_dashboard.py      # dashboard tương tác có bộ lọc
```

Chạy từng bước (thứ tự là bắt buộc vì mỗi bước đọc kết quả của bước trước):

```bash
python analysis/01_load_validate.py
python analysis/02_data_quality.py
python analysis/03_descriptive_eda.py
python analysis/04_correlation.py
python analysis/05_visualization_25_charts.py
python analysis/06_group_analysis.py
python analysis/07_anova.py
python analysis/08_dashboard.py
```

Các script dùng `pathlib` và vị trí file, nên chạy được từ bất kỳ thư mục nào. Tên file bắt đầu bằng số
không thể import bằng `python -m`, nên chạy trực tiếp bằng `python analysis/<tên>.py`.

## 4. Cấu trúc

```
analysis/
├── README.md
├── requirements.txt
├── config.py                       đường dẫn, danh sách cột, tham số (một nơi duy nhất)
├── 00_run_all.py                   chạy toàn bộ pipeline
├── 01_load_validate.py             nạp dữ liệu, overview, trùng ID, đối chiếu 3 bản chuẩn hóa
├── 02_data_quality.py              missing, số âm, boolean, ngày, list hỏng, chuẩn hóa phân loại, biến dẫn xuất
├── 03_descriptive_eda.py           mean/median/mode, phân tán, hình dạng, ngoại lệ, percentile
├── 04_correlation.py               Pearson, Spearman, Holm, kiểm chứng tính bất biến qua phép affine
├── 05_visualization_25_charts.py   25 biểu đồ (5 nhóm × 5 dạng) + ghi chú bắt buộc
├── 06_group_analysis.py            groupby, pivot, value_counts; phần mở rộng K-Means
├── 07_anova.py                     boxplot, Levene, ANOVA/Welch/Kruskal, eta², hậu kiểm, Holm
├── 08_dashboard.py                 dashboard tĩnh + Streamlit (bộ lọc, KPI, chart, nhận xét, syntax); RQ1-RQ6
├── utils/                          hàm dùng chung
│   ├── logger.py                   log ra màn hình và file
│   ├── parsing.py                  parse list/boolean an toàn, làm sạch phân loại
│   ├── stats_tests.py              Welch ANOVA, eta², Games-Howell, Tukey, Holm, IQR, suy luận phép scaling
│   ├── data_io.py                  đọc/ghi dữ liệu, bảng, hình
│   ├── plotting.py                 tiện ích vẽ, nhóm lớn nhất, lấy mẫu
│   └── clustering.py               ma trận đặc trưng, chuẩn hóa, đánh giá k
├── data/
│   ├── raw/                        dữ liệu gốc (không đưa vào gói)
│   └── processed/                  ba bản chuẩn hóa (không đưa vào gói)
├── outputs/
│   ├── figures/                    PNG 200 dpi (25 biểu đồ, dashboard, biểu đồ phụ)
│   ├── tables/                     CSV kết quả, chart_catalog.csv, analysis_dataset.csv
│   └── reports/                    chart_notes.md, anova_report.md, data_quality_notes.md, rq_answers.md
│       └── logs/                   log từng bước (kể cả log kiểm định)
└── tests/                          kiểm thử đơn vị, kiểm thử cấu trúc, make_synthetic.py
```

## 5. Ánh xạ sản phẩm bàn giao

| Mã  | Sản phẩm                     | Nơi tạo                                                                                                        |
| --- | ---------------------------- | -------------------------------------------------------------------------------------------------------------- |
| D1  | Báo cáo chất lượng dữ liệu   | `01`, `02` → `missing_report.csv`, `invalid_values_report.csv`, `data_dictionary.csv`, `data_quality_notes.md` |
| D2  | Thống kê mô tả               | `03` → `descriptive_stats.csv`, `categorical_value_counts.csv`, `star_count_percentiles.csv`                   |
| D3  | Bộ biểu đồ EDA               | `05` → 25 PNG, `chart_catalog.csv`; `04` → bảng tương quan                                                     |
| D4  | Bảng phân tích nhóm          | `06` → `groupby_summary.csv`, `pivot_*.csv`                                                                    |
| D5  | Kết quả ANOVA                | `07` → `anova_results.csv`, `anova_posthoc.csv`, `anova_report.md`                                             |
| D6  | Kết quả clustering (mở rộng) | `06` → `cluster_k_selection.csv`, `cluster_profile.csv`, `cluster_stability_ari.csv`, `cluster_labels.csv`     |
| D7  | Dashboard                    | `08` → `dashboard_static.png`; `streamlit run analysis/08_dashboard.py`                                        |
| D8  | Mã nguồn                     | toàn bộ `analysis/`                                                                                            |
| D9  | Tài liệu giải thích biểu đồ  | `05` → `chart_notes.md` (câu hỏi, dữ liệu, cách đọc, nhận xét, giới hạn, syntax)                               |

## 6. Quy ước quan trọng

- **Số thật lấy từ `raw`.** Các bản chuẩn hóa chỉ dùng để so thang đo và kiểm chứng; không đọc như số stars thật.
- **Không dùng `star_count`/`forks_count` hay `*_bin` làm feature giải thích** một biến mục tiêu được tạo từ chúng. K-Means cũng không dùng stars/forks.
- **Không gộp ba bản chuẩn hóa.** Mỗi bản được đối chiếu với raw theo `repo_id` riêng.
- **Không ghi đè raw.** Số âm được đặt NaN và có cờ; ngoại lệ được đánh dấu, không xóa.
- **Thời gian là snapshot.** `collected_at` là thời điểm thu thập. Không suy ra lịch sử tăng trưởng stars/forks.
- **Nhóm hiếm** (dưới 30 repo) gom thành `Khác (nhóm hiếm)`; tiêu chí ghi trong `rare_category_rules.csv`.
- **Nhiều kiểm định** được hiệu chỉnh Holm.

## 7. Lưu ý diễn giải

Tương quan và ANOVA chỉ cho thấy mối liên hệ hoặc khác biệt thống kê, không chứng minh nhân quả.
Với cỡ mẫu lớn, p-value có thể rất nhỏ dù hệ số hoặc η² nhỏ; luôn đọc cùng hệ số và cỡ mẫu.
Phần nhận xét trong `chart_notes.md`, `anova_report.md`, `rq_answers.md` chỉ liệt kê con số tính từ dữ liệu.
Diễn giải định tính cần được nhóm viết và rà soát sau khi xem kết quả thật.
`tests/make_synthetic.py` tạo dữ liệu tổng hợp có lỗi chủ đích để thử pipeline; kết quả trên dữ liệu đó không có ý nghĩa thực nghiệm.
