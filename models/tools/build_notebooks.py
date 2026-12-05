"""Sinh 4 notebook bàn giao (01-04) từ các hàm trong src/.

Notebook chỉ gọi hàm trong src/ để không lặp logic. Chạy:
    python tools/build_notebooks.py
Notebook 02-03 đọc bảng trong outputs/ nên cần chạy scripts/run_pipeline.py trước.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path.cwd().parent))  # notebook nằm trong notebooks/\n"
    "import pandas as pd\n"
    "pd.set_option('display.max_columns', 30)\n"
    "from sklearn.model_selection import KFold\n"
    "from src import config as C\n"
)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


NB01 = [
    md("""
# 01 – Huấn luyện mô hình (Deliverable 01)
Mục tiêu: kiểm tra dữ liệu, tạo target và feature, chia Train/Test, huấn luyện 5 mô hình trên cùng một cách chia.
Chạy cùng quy trình trên cả ba phiên bản (MinMax, Scale, Z-score) để so sánh tác động của preprocessing.
"""),
    code(SETUP + "\nfrom src.data_validation import load_raw, load_processed, validate_raw, validate_processed\n"
          "from src.training import assemble_dataset, split_dataset\n"
          "from src.target import build_popularity_score\n"
          "from src.modeling import model_specs\n"
          "from src.evaluation import cross_validate_models"),
    md("## 2.3 Kiểm tra dữ liệu raw"),
    code("raw = load_raw()\nvalidate_raw(raw)"),
    md("""
## 2.3 Kiểm tra ba phiên bản chuẩn hóa
Phép biến đổi được suy luận từ dữ liệu (không giả định). Với phiên bản `scale`, nếu kết quả
ghi "không phân biệt được" nghĩa là dữ liệu không đủ để chọn một phép biến đổi duy nhất; khi đó cần đọc lại code tạo file.
"""),
    code("""
VERSIONS = list(C.DATASET_FILES)   # chỉnh nếu chỉ muốn chạy một phiên bản
for v in VERSIONS:
    proc = load_processed(v)
    rep = validate_processed(raw, proc, v)
    print(f"[{v}] phương pháp: {rep['dominant_method']} | dòng: {rep['rows']} | khớp raw: {rep['rows_matched_raw']}")
    print("  cột star/fork gốc:", rep['leakage_source_cols_present'], "| cột bin:", rep['binned_columns'])
    print(pd.DataFrame(rep['columns']).T[['method', 'expectation_ok']])
"""),
    md("## 3.1 Target: PopularityScore = (StarPercentile + ForkPercentile) / 2"),
    code("target = build_popularity_score(raw)\ntarget['popularity_score'].describe()"),
    md("""
## 3.2 – 3.3 Feature, chống leakage và chia Train/Test
X không chứa star/fork/bin hay cột định danh. Chia 80/20, random_state cố định, kiểm tra repo không trùng giữa hai tập.
"""),
    code("""
X, y, groups, ids = assemble_dataset(raw, load_processed('zscore'))
tr, te = split_dataset(groups)
print('X:', X.shape, '| Train:', len(tr), '| Test:', len(te))
print('repo_id trùng giữa Train và Test:', len(set(ids.iloc[tr]) & set(ids.iloc[te])))
X.head()
"""),
    md("## 3.4 – 3.5 Huấn luyện, Cross Validation 5-fold (trên Train) và tuning"),
    code("""
cv = KFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
rows = []
for v in VERSIONS:
    X, y, groups, ids = assemble_dataset(raw, load_processed(v))
    tr, te = split_dataset(groups)
    results = cross_validate_models(model_specs(C.feature_columns()), X.iloc[tr], y.iloc[tr], cv)
    for name, r in results.items():
        rows.append({"dataset": v, **r["summary"]})
summary = pd.DataFrame(rows)
summary
"""),
    md("""
### Nhận xét (điền sau khi chạy trên dữ liệu thật)
- Mô hình nào có CV R² cao nhất và độ lệch chuẩn giữa các fold ra sao?
- Phiên bản dữ liệu nào cho kết quả tốt nhất? Chênh lệch có đáng kể không?
- Lưu ý: chưa có số liệu thật trong tài liệu này; không điền số minh họa.
"""),
]

NB02 = [
    md("""
# 02 – Đánh giá và lựa chọn mô hình (Deliverable 02)
Đọc kết quả đã sinh bởi `scripts/run_pipeline.py`. Lựa chọn mô hình dựa trên CV, không dựa trên Test.
"""),
    code(SETUP + "\nimport matplotlib.pyplot as plt"),
    md("## 4.2 Bảng so sánh (CV và Test)"),
    code("""
comp = pd.read_csv(C.OUTPUTS_DIR / 'model_comparison.csv')
comp[['dataset', 'model', 'cv_r2_mean', 'cv_r2_std', 'cv_mae', 'cv_rmse', 'test_r2', 'test_mae', 'test_rmse']]
"""),
    md("## 4.3 Overfitting / Underfitting: so sánh Train và Validation"),
    code("""
comp[['dataset', 'model', 'train_r2_mean', 'cv_r2_mean', 'overfit_gap_r2']].sort_values('overfit_gap_r2', ascending=False)
"""),
    md("""
Quy ước đọc: Underfitting khi cả Train và Validation đều thấp; Overfitting khi Train cao nhưng Validation thấp đáng kể
(gap lớn). Generalization tốt khi hai giá trị gần nhau và cùng ở mức hợp lý.
"""),
    md("## 4.4 Kết quả tuning (GridSearch)"),
    code("""
grid = pd.read_csv(C.OUTPUTS_DIR / 'hyperparameter_results.csv')
grid.sort_values(['model', 'rank_test_r2']).groupby('model').head(3)
"""),
    md("""
## 4.5 Tiêu chí lựa chọn mô hình cuối cùng
Chọn mô hình có CV R² cao, độ lệch chuẩn nhỏ, khoảng cách Train–Validation không lớn, và đủ đơn giản để demo.
Sau khi chốt, đánh giá Test **một lần**. Không quay lại chỉnh grid dựa trên Test.
"""),
    md("""
### Kết luận (điền sau khi chạy)
- Mô hình được chọn: ...
- Lý do so với các mô hình khác: ...
"""),
]

NB03 = [
    md("""
# 03 – Trực quan hóa và phân tích (Deliverable 03)
Biểu đồ được lưu vào `figures/`. Mỗi biểu đồ cần đi kèm nhận xét; phần nhận xét phải điền từ kết quả thật.
"""),
    code(SETUP + "\nfrom IPython.display import Image, display\nfrom src import visualization as V\n"
          "from src.packaging import load_bundle"),
    md("""
Lưu ý: chạy `scripts/run_pipeline.py` trước để có các bảng trong `outputs/`.
"""),
    code("""
comp = pd.read_csv(C.OUTPUTS_DIR / 'model_comparison.csv')
preds = pd.read_csv(C.OUTPUTS_DIR / 'test_predictions.csv')
imp = pd.read_csv(C.OUTPUTS_DIR / 'feature_importance.csv')
cv_long = pd.read_csv(C.OUTPUTS_DIR / 'cross_validation_results.csv')
best = load_bundle()
print('Mô hình đang đóng gói:', best['model_name'], '| phiên bản:', best['dataset_version'])
"""),
    md("## Actual vs Predicted và Residual Plot"),
    code("""
V.plot_actual_vs_predicted(preds['actual'], preds['predicted'])
V.plot_residuals(preds['predicted'], preds['residual'])
display(Image(str(C.FIGURES_DIR / 'actual_vs_predicted.png')), Image(str(C.FIGURES_DIR / 'residual_plot.png')))
"""),
    md("## Distribution Plot"),
    code("""
V.plot_distribution(preds['actual'], preds['predicted'])
display(Image(str(C.FIGURES_DIR / 'distribution_plot.png')))
"""),
    md("## Model Comparison và Cross Validation"),
    code("""
V.plot_model_comparison(comp)
V.plot_cv_scores(cv_long[cv_long['metric'] == 'r2'])
display(Image(str(C.FIGURES_DIR / 'model_comparison.png')), Image(str(C.FIGURES_DIR / 'cross_validation.png')))
"""),
    md("""
## Feature Importance (Permutation)
Đây là mức giảm R² khi xáo trộn một feature, mô tả sự phụ thuộc của mô hình. Không phải bằng chứng nhân quả.
"""),
    code("""
V.plot_feature_importance(imp)
imp
"""),
    md("""
### Nhận xét (điền sau khi chạy)
- Mô hình dự đoán tốt ở nhóm repository nào, kém ở nhóm nào?
- Các feature đóng góp lớn nhất và cách diễn giải thận trọng.
"""),
]

NB04 = [
    md("""
# 04 – Đóng gói mô hình và Demo (Deliverable 04)
"""),
    code(SETUP + "\nimport subprocess\nfrom src.packaging import load_bundle\nfrom src.predict import predict_repository"),
    md("## 6.1 Kiểm tra load lại Pipeline trong tiến trình mới"),
    code("""
bundle = load_bundle()
print('Mô hình:', bundle['model_name'], '| features:', len(bundle['features']))
check = subprocess.run(
    [sys.executable, '-c', "import sys; sys.path.insert(0, '..'); from src.packaging import load_bundle; "
     "b = load_bundle(); print('OK', type(b['model']).__name__)"],
    capture_output=True, text=True, cwd=str(Path.cwd()))
print(check.stdout.strip() or check.stderr[-500:])
"""),
    md("## 6.2 Dự đoán cho một repository mới"),
    code("""
new_repo = {
    'primary_language': 'Python', 'languages': 'Python, Shell', 'description': 'A CLI tool for data pipelines',
    'read_me': '# Tool', 'topics': 'data, cli', 'created_at': '2021-03-10', 'pushed_at': '2025-09-01',
    'open_issues_count': 8, 'size_kb': 1500, 'has_issues': True, 'has_wiki': False,
    'license_key': 'mit', 'default_branch': 'main',
}
predict_repository(new_repo, bundle=bundle)
"""),
    md("""
## 6.3 Demo giao diện
Chạy `streamlit run demo/app.py` từ thư mục gốc `models/`. Kết quả chỉ là điểm phổ biến tương đối
trong dataset tại thời điểm thu thập, không phải dự báo số Stars trong tương lai.
"""),
]


def build():
    out = ROOT / "notebooks"
    out.mkdir(parents=True, exist_ok=True)
    books = {
        "01_model_training.ipynb": NB01,
        "02_model_evaluation.ipynb": NB02,
        "03_model_visualization.ipynb": NB03,
        "04_model_deployment_demo.ipynb": NB04,
    }
    for fname, cells in books.items():
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, out / fname)
        print("wrote", out / fname)


if __name__ == "__main__":
    build()
