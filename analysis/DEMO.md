# Hướng dẫn demo — GitHub Repository Analytics (IE313)

## 1. Chuẩn bị
Giải nén, mở terminal tại thư mục analysis. Dùng Python 3.11 hoặc 3.12.

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python 00_run_all.py
python -m streamlit run 08_dashboard.py
```
Mở http://localhost:8501. Có thể chạy trực tiếp lệnh Streamlit nếu dùng kết quả batch đã đóng gói. Dừng bằng Ctrl+C.

## 2. Kịch bản trình bày (5–7 phút)

| Thời gian | Thao tác | Nội dung nói |
|---|---|---|
| 0:00–0:45 | Tổng quan, bộ lọc mặc định | Mục tiêu: khám phá các yếu tố liên quan đến độ phổ biến repository qua stars và forks. |
| 0:45–1:30 | Độ phân bố-độ trải | Median stars 1.713, mean 4.670,5; phân phối lệch phải mạnh. |
| 1:30–2:15 | Tương quan | Spearman stars–forks = 0,725 trên toàn mẫu; không chứng minh nhân quả. |
| 2:15–3:15 | Sidebar: Tùy chọn, chỉ chọn Python | KPI và biểu đồ cập nhật; KPI số ngôn ngữ và biểu đồ so sánh ngôn ngữ được ẩn. Trả lại Tất cả. |
| 3:15–4:30 | Topics, Top 10, chọn chủ đề và đổi thang đo | Giải thích số repo theo topic và tỷ lệ trong cohort năm tạo; một repo có thể có nhiều topic. |
| 4:30–5:15 | Bản dữ liệu log1p rồi raw | Bảng chuẩn hóa thay đổi, KPI và biểu đồ giữ đơn vị gốc. |
| 5:15–6:15 | Gom nhóm & ANOVA, Kết luận | Kết quả ANOVA và K-Means là toàn mẫu; khác biệt thống kê không đồng nghĩa tác động lớn. |

## 3. Hình minh họa từ kết quả có sẵn

![Phân phối stars](outputs/figures/01_histogram_stars.png)

![Tương quan](outputs/figures/07_correlation_heatmap.png)

## 4. Kiểm tra trước khi báo cáo
- Mở đủ các mục menu; thử chọn một ngôn ngữ, nhiều ngôn ngữ, không chọn ngôn ngữ.
- Thử Topics, thay Top N, tải CSV; thử đổi năm, giấy phép, Wiki và Issues.
- Nếu thiếu bảng kết quả, chạy lại 00_run_all.py; nếu thiếu thư viện, cài requirements.txt.
- Dữ liệu là snapshot, không diễn giải cohort như lịch sử tăng trưởng stars/forks.
- Các số liệu trên lấy từ outputs/reports/rq_answers.md đã có trong gói, không phải phép đo trực tiếp từ phiên demo mới.

## 5. Cấu trúc và nội dung bàn giao
- data/raw: github_clean.csv (đầu vào đã làm sạch).
- data/processed: các bản chuẩn hóa, mã hóa và báo cáo tiền xử lý.
- data/tables: dataset phân tích và bảng kết quả do pipeline sinh ra.
- outputs/figures: hình biểu đồ; outputs/reports: báo cáo và log.
- 01–07: kiểm tra, chất lượng, mô tả, tương quan, trực quan, gom nhóm và ANOVA; 08: dashboard; 09: báo cáo Word.
