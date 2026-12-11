# IE313 — GitHub Repository Popularity

Python 3.11 hoặc 3.12. Mở terminal tại thư mục chứa 00_run_all.py.

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python 00_run_all.py
python -m streamlit run 08_dashboard.py
```

Mở http://localhost:8501. Ctrl+C để dừng server. Không đổi tên dữ liệu.

Pipeline 01–08 giữ kiến trúc cũ, 09 xuất Word. Dữ liệu nằm trong data/raw và data/processed. Các bảng và hình nằm trong data/tables, outputs/figures; báo cáo và log trong outputs/reports. eda_outputs.py và parsing.py ở thư mục gốc là mã xuất dữ liệu gốc, không phải entrypoint. Không chạy chúng.

Các bảng numeric không có ID: kiểm tra nhất quán cột chung và tái tạo biến đổi trước khi gắn ID theo vị trí. Ma trận sparse không có ID: chỉ tổng hợp đặc trưng, không nối với stars. MinMax/Zscore/Robust được áp dụng sau log1p, không phải trực tiếp trên raw. Dashboard giữ KPI và biểu đồ ở thang gốc, bảng chuẩn hóa riêng. ANOVA và K-Means hiển thị toàn mẫu. Không suy diễn nhân quả hay tăng trưởng lịch sử.

Kiểm thử: pipeline batch và pytest đã chạy trên dữ liệu thật trong môi trường Linux. Streamlit chưa được cài trong môi trường kiểm thử do không có mạng, cần kiểm tra localhost trên máy người dùng. 25 biểu đồ giữ danh mục của project cũ (5 nhóm, mỗi nhóm 5), không trùng hoàn toàn danh sách ví dụ trong slide.

## Demo và trình bày
Xem [DEMO.md](DEMO.md) để chạy thử và trình bày trong 5–7 phút. Các CSV đầu vào và kết quả đều nằm trong `data/`; hình và báo cáo nằm trong `outputs/`. File hướng dẫn Word cũ được giữ để tham khảo, ưu tiên README này cho đường dẫn hiện hành.
