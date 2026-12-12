# GitHub repository popularity — EDA

Nguồn chính: Google Drive, bổ sung raw và feature/manifest từ nhóm. Không sửa dữ liệu nguồn. Mở `src/` trong VS Code (Python + Jupyter), chọn kernel Python, chạy Run All từng notebook 00–09. Notebook 09 đọc bảng từ 06. Kết quả lưu tại outputs. Không dùng các biến đổi EDA-only cho CV/Holdout. Không dùng stars/forks làm X.

Cài đặt từ thư mục analysis: `python -m pip install -r requirements.txt`.

Hai script preprocessing gốc không được chạy lại: thiếu dependency và không thuộc nhiệm vụ tạo feature. Các notebook mới đọc đầu ra đã cung cấp. Không có metadata khóa dòng sparse; chỉ phân tích tổng hợp. Raw không có enrichment_status. Biểu đồ thời gian là cohort snapshot.

## Dashboard (Windows)
From the extracted analysis directory, using your existing environment:

```powershell
C:\PY\.venv\Scripts\python.exe -m pip install -r requirements.txt
C:\PY\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Use localhost:8501. The paths above are example commands, not hard-coded application paths. Static outputs are full-dataset results. Dashboard runtime and browser layout have not been verified in the review environment.
