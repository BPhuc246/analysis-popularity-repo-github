# Lịch sử thay đổi

## 12/12/2026 — Báo cáo EDA, Dashboard và tài liệu bàn giao

- Hoàn thiện và tạo báo cáo Word `outputs/reports/eda.docx` bằng `generate_eda_report.py`, dựa trên số liệu của project: 36 hình, 20 bảng và 7 chú thích nguồn dạng footnote. Bản render gồm 50 trang đã được kiểm tra hình thức, kể cả xem lại năm trang biểu đồ tròn sau chỉnh tương phản; chi tiết tại `KIEM_THU.md`. Bổ sung dependency `python-docx` để tái tạo báo cáo.
- Notebook `09_summary.ipynb` gọi generator bằng `sys.executable` và đường dẫn tương đối với root project, sau đó hiển thị `REPORT.md` bằng UTF-8. Xóa output/execution count của cell thay đổi để không giữ kết quả lịch sử chưa tương ứng; giữ nguyên cell cấu hình. Đã thực thi cả hai code cell bằng Python cùng môi trường và xác nhận Word/Markdown được sinh lại thành công.
- Rà soát Dashboard theo yêu cầu trình bày: mục đích, số liệu, giải thích, chú thích phạm vi/đơn vị và cú pháp nằm dưới biểu đồ; giữ khả năng mở mã đầy đủ. Tự chọn màu chữ phần trăm theo độ tương phản của lát cắt trong năm biểu đồ tròn; mã đầy đủ dưới hình được đồng bộ.
- Hướng dẫn demo chuyển sang thao tác trực tiếp trên Dashboard: bộ lọc, biểu đồ, topics, tương quan, ANOVA và gom nhóm; notebook là tài liệu đối chiếu.
- Viết lại README với môi trường `.venv` tương đối trong `analysis`, lệnh chạy Windows/Linux/macOS, lệnh tạo báo cáo và kiểm thử. Các hướng dẫn không phụ thuộc vị trí clone repository hoặc môi trường riêng của một thành viên.
- Rà soát đường dẫn trong mã nguồn, notebook, Markdown và tài liệu Word. Giữ metadata đường dẫn gốc của preprocessing như thông tin xuất xứ; chúng không được dùng làm cấu hình runtime.
- Bổ sung quy tắc bỏ qua cache, môi trường ảo và file khóa/tạm; không bỏ qua báo cáo Word, các bảng hoặc biểu đồ cần bàn giao.
- Lượt kiểm thử đầy đủ cuối đạt 15/15 trong 28,114 giây trước chỉnh màu biểu đồ tròn; hai kiểm thử mục tiêu sau chỉnh màu đạt trong 1,790 giây, số đếm không đổi; máy chủ Streamlit trả HTTP 200 ở endpoint kiểm tra sức khỏe; kiểm tra nút tải bằng báo cáo Word thật không làm đổi file. Generator chạy được từ trong và ngoài thư mục `analysis`. 20 file dữ liệu đầu vào giữ nguyên từng byte so với ZIP gốc. Chi tiết và giới hạn tại `KIEM_THU.md`.

### Giới hạn còn cần đọc cùng kết quả

- Giữ 25 biểu đồ của notebook 07; các dạng hình vẽ lặp lại, không tuyên bố có 25 loại khác nhau.
- ANOVA không kèm kết luận cho mọi cặp nhóm khi chưa có hậu kiểm; p-value cần đọc cùng kích thước hiệu ứng và giả định.
- Mẫu, thời điểm đo và thiếu metadata khóa dòng đặt giới hạn cho suy rộng, phân tích theo thời gian và ghép sparse với target.
- Chỉ các môi trường và hình thức kiểm thử được nêu cụ thể trong `KIEM_THU.md` mới được xem là đã kiểm tra.

## Bản nền trước lần bàn giao này

- Có notebook 00–09, dữ liệu raw/clean/features, các bảng EDA, 25 hình trực quan và báo cáo tóm tắt Markdown.
- Có thống kê độ phân tán/hình dạng, tương quan, lựa chọn K bằng silhouette, PCA và ANOVA.
- Dashboard dùng Streamlit/Matplotlib, đã có bộ lọc và các phần giải thích; tài liệu README/DEMO/KIEM_THU chưa đồng bộ với phiên bản mã nguồn.

Phần lịch sử này mô tả xuất xứ của bản nền, không thay thế log tái kiểm thử của bản bàn giao hiện tại.
