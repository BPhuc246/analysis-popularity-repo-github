# Demo trực tiếp Dashboard IE313

Demo là mở ứng dụng, thao tác trên giao diện và giải thích kết quả. Mục tiêu là cho người xem hiểu dữ liệu, cách đọc biểu đồ và giới hạn của kết luận.

## 1. Mở ứng dụng

Từ thư mục `analysis`, sau khi cài môi trường theo [README.md](README.md):

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Nếu đang dùng một môi trường đã được kích hoạt:

```powershell
python -m streamlit run dashboard/app.py
```

Mở Local URL hiện trong terminal; giữ terminal chạy trong lúc trình bày.

## 2. Kịch bản 6–8 phút

| Thứ tự | Mục và thao tác | Nội dung trình bày |
|---|---|---|
| 1 | **Tổng quan**; xem số mẫu và phân phối. | Giới thiệu đề tài, các nguồn raw/clean/features và công thức popularity. Target là chỉ số thứ hạng, không phải xác suất. |
| 2 | Chọn **Python**, thêm **JavaScript**, thử khoảng popularity rồi **Đặt lại bộ lọc**. | Cho thấy phạm vi mẫu và biểu đồ thay đổi. Chọn một ngôn ngữ vẫn giữ bộ lọc và biểu đồ; một nhóm không đủ để so sánh giữa các nhóm. |
| 3 | **Chất lượng**; xem bảng nguồn và biểu đồ thiếu. | Giải thích số dòng, cột thiếu, độ phủ, thời điểm thu thập/enrichment và giới hạn lựa chọn mẫu. Trang này ghi rõ toàn mẫu. |
| 4 | **Thống kê & chuẩn hóa**; chọn `size_kb`, thử log1p. | Đọc mean, median, IQR và độ lệch. Phân biệt cờ ngoại lệ trên raw với các điểm ngoài râu boxplot khi vẽ trên log. |
| 5 | **25 biểu đồ**; chọn một biểu đồ tiêu biểu trong từng nhóm cần trình bày. | Nêu câu hỏi, đọc hình/số liệu, giải thích rồi chỉ cú pháp bên dưới. Có thể mở mã đầy đủ khi được hỏi cách vẽ. |
| 6 | **Chủ đề & văn bản**; xem top topic và độ phủ theo cohort. | Một repo có nhiều topic nên tổng tỷ lệ có thể vượt 100%. So sánh cohort không phải lịch sử thay đổi tag. Vector TF-IDF rỗng không đồng nhất dữ liệu gốc bị thiếu. |
| 7 | **Tương quan**; đổi Pearson/Spearman và đọc heatmap. | Nêu chiều và mức độ liên hệ, n hợp lệ theo cặp. Tương quan không chứng minh nhân quả. |
| 8 | **Gom nhóm & ANOVA**; xem kiểm định rồi chuyển K-means. | Đọc p cùng giả định và eta²; giải thích lựa chọn K, PCA và đặc điểm cụm. Target không được dùng để fit K-means. |
| 9 | **Kết luận**; mở hoặc tải báo cáo Word đã tạo. | Tóm tắt phát hiện chính, độ lớn hiệu ứng và giới hạn suy rộng. |

Mỗi biểu đồ trình bày theo bốn ý: **biểu đồ trả lời gì → số liệu cụ thể → giải thích hình dạng/chênh lệch → giới hạn**. Cú pháp giúp đối chiếu cách tạo biểu đồ; notebook là tài liệu bổ sung khi cần giải thích pipeline.

## 3. Phạm vi dữ liệu khi thao tác

- Tổng quan, thống kê, 25 biểu đồ, topic gốc, tương quan và ANOVA cập nhật theo bộ lọc.
- Chất lượng nguồn, các file chuẩn hóa và sparse cung cấp sẵn có nhãn toàn mẫu; không tự nối các hàng thiếu khóa theo vị trí.
- K-means cho chọn toàn bộ dữ liệu hoặc mẫu đang lọc. Lần đầu có thể cần thời gian tính; kết quả được cache theo dữ liệu đầu vào.
- Popularity giữ nguyên thứ hạng từ mẫu gốc sau lọc. Không diễn giải trung bình toàn mẫu gần 0,5 như mức phổ biến tuyệt đối của GitHub.

## 4. Trước buổi trình bày

Mở Dashboard trên đúng máy dùng để trình bày. Thử menu, bộ lọc một ngôn ngữ, nút đặt lại, trạng thái không có dữ liệu và hộp cú pháp. Xem kích thước chữ khi chiếu màn hình. Mở sẵn báo cáo `outputs/reports/eda.docx` để đối chiếu khi cần.

Kết quả kiểm thử tự động và các phần chưa xác nhận nằm trong [KIEM_THU.md](KIEM_THU.md). Bản Dashboard giữ 25 biểu đồ gốc; nếu giảng viên yêu cầu năm loại hình vẽ khác nhau trong từng nhóm, cần đánh giá yêu cầu đó riêng với notebook 07.
