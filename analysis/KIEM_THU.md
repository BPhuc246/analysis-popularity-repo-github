# Kiểm thử Dashboard và tính di chuyển — 12/12/2026

## 1. Môi trường kiểm thử

Bản Dashboard: `APP_VERSION = 2026.12-eda-handoff`.

| Thành phần | Phiên bản |
|---|---|
| Hệ điều hành | Linux |
| Python | 3.12.16 |
| Streamlit | 1.40.2 |
| pandas | 2.2.3 |
| NumPy | 2.3.5 |
| Matplotlib | 3.10.8 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |

## 2. Kết quả đã chạy trên bản Dashboard hiện tại

**15/15 kiểm thử đạt**, exit code 0, thời gian 28,114 giây trong lượt chạy đầy đủ cuối. Lượt này chạy trước chỉnh sửa riêng màu chữ phần trăm trên biểu đồ tròn; thay đổi màu được kiểm tra mục tiêu riêng, không làm thay đổi thống kê.

Lệnh từ thư mục `analysis`, với môi trường đã cài dependencies:

```powershell
python -m unittest discover -s tests -p test_dashboard_demo.py -v
```

Các kiểm tra gồm:

- Nối clean/features bằng `repo_id`, kể cả khi đảo thứ tự hàng features.
- Giữ nguyên popularity sau lọc; số liệu của nhóm ngôn ngữ khớp dữ liệu nguồn.
- Thống kê mô tả, tương quan theo cặp không thiếu và ANOVA khớp bảng đối chiếu.
- Welch ANOVA tính trực tiếp khớp SciPy trên phiên bản hỗ trợ `equal_var=False`.
- Topic được đếm theo repository, loại tag trùng trong cùng repo và dùng đúng mẫu số độ phủ.
- Cả 25 biểu đồ có mục đích, diễn giải định lượng, giải thích và mã đầy đủ thực thi được.
- Cả năm nhóm gallery đều hiển thị năm khối cú pháp vẽ chính bên ngoài hộp mở rộng khi chọn xem cả nhóm.
- Có nhãn rõ cho mục đích, đọc số liệu, chú thích hình/trục/đơn vị và nguồn/phạm vi.
- Tám menu chạy với toàn mẫu, mẫu rỗng và mẫu chỉ có một repository, không phát sinh exception.
- Chọn một ngôn ngữ vẫn có biểu đồ; bộ lọc và nút đặt lại hoạt động.
- Nút tải Word được kiểm tra trong hai trường hợp: chưa có báo cáo và có file DOCX hợp lệ tại đường dẫn tương đối trong project. Kiểm thử dùng file mẫu riêng, không thay nội dung báo cáo bàn giao.

Kiểm tra bổ sung giao diện K-means bằng AppTest: không có exception; hiển thị hai hình chọn K/PCA và hai khối cú pháp luôn nhìn thấy.

Sau khi sửa tương phản chữ phần trăm của biểu đồ tròn, **2/2 kiểm thử mục tiêu đạt trong 1,790 giây**: `test_all_25_charts_have_explanation_and_executable_syntax` và `test_chart_denominators_and_cohort_counts`. Kiểm thêm năm biểu đồ tròn trên ba phạm vi (toàn mẫu, chỉ Python, một repository): màu chữ chuyển trắng/tối theo màu lát cắt, tổng số đếm giữ nguyên.

Kiểm tra bổ sung với chính báo cáo Word bàn giao: nút **Tải báo cáo EDA (.docx)** và chú thích phạm vi toàn mẫu hiển thị trên trang Tổng quan; ứng dụng không có exception, file DOCX hợp lệ và hàm băm trước/sau kiểm tra giống nhau. Kiểm tra này không ghi đè báo cáo.

Máy chủ Streamlit đã khởi động ở chế độ headless; đường dẫn kiểm tra sức khỏe `/_stcore/health` trả HTTP 200 với nội dung `ok`, sau đó tiến trình được dừng có kiểm soát.

Bằng chứng máy đọc được: `outputs/reports/dashboard_audit.json`. Log lượt kiểm thử cuối: `outputs/reports/dashboard_tests_final.txt`. File `outputs/reports/dashboard_tests_completion.txt` chỉ lưu phần kết thúc của lượt kiểm thử trước, không phải toàn bộ transcript của tiến trình.

## 3. Phát hiện và thay đổi sau đánh giá Dashboard

Bản đầu vào đã có phần giải thích và mã đầy đủ, nhưng cú pháp nằm trong hộp mở rộng đóng mặc định nên dễ bị bỏ sót khi trình bày. Chú thích trục/đơn vị và nguồn/phạm vi cũng chưa có nhãn nhất quán.

Bản cập nhật đưa cú pháp vẽ chính ra ngay dưới từng biểu đồ, giữ mã chuẩn bị dữ liệu và vẽ đầy đủ trong hộp mở rộng, chuẩn hóa các nhãn giải thích và thêm nút tải báo cáo Word ở đầu Dashboard. Công tắc ở thanh bên chỉ điều khiển việc mở sẵn mã đầy đủ; cú pháp rút gọn vẫn hiển thị mặc định.

## 4. Báo cáo Word và notebook tổng kết

- Đã tạo `outputs/reports/eda.docx`: 36 hình, 20 bảng và 7 chú thích nguồn dạng footnote của Word. Bản render để kiểm tra có 50 trang.
- Generator chạy thành công cả khi thư mục làm việc là `analysis` và khi gọi từ bên ngoài project. Không cần chỉnh đường dẫn cục bộ trong mã nguồn.
- Hai code cell của `src/09_summary.ipynb` đã được thực thi bằng Python trong cùng môi trường; cell cuối gọi generator, tạo lại Word/Markdown rồi hiển thị nội dung Markdown UTF-8. Log: `outputs/reports/notebook09_execution.log`.
- Cell cấu hình được giữ nguyên. Cell đổi sang gọi generator đã xóa output/execution count lịch sử trong file notebook; việc thực thi kiểm tra được ghi trong log riêng.
- Đã kiểm tra hình thức đủ 50 trang render: hình, nguồn, diễn giải và cú pháp đầy đủ; không có trang trống ngoài ý muốn, nhãn bị cắt hoặc code tràn trang. Sau khi chỉnh tương phản chữ phần trăm, đã xem lại năm trang biểu đồ tròn 40–44 và xác nhận chữ trắng/tối đọc rõ trên từng lát cắt. Đối chiếu hàm băm PNG xác nhận 45 trang còn lại không đổi so với bản đã kiểm tra. Kết quả rà soát hình thức bản cuối: đạt.

## 5. Rà soát đường dẫn và đầu vào

- README/DEMO dùng đường dẫn tương đối từ `analysis`; không còn lệnh phụ thuộc môi trường cá nhân.
- Không còn đường dẫn runtime cố định theo một máy trong README/DEMO, mã Python hoặc cell nguồn notebook đã rà soát của bản bàn giao.
- Hai trường đường dẫn preprocessing còn trong manifest/output notebook là metadata lịch sử, không phải cấu hình runtime; được giữ nguyên.
- 20 file dữ liệu đầu vào được đối chiếu với ZIP gốc, giống nhau từng byte sau các thay đổi của lần bàn giao này.
- Các liên kết tài liệu tương đối trong README trỏ tới file có trong module.

Chi tiết tại [PORTABILITY_AUDIT.md](PORTABILITY_AUDIT.md).

## 6. Giới hạn của xác nhận

- Dashboard đã được kiểm tra logic, widget bằng AppTest, hình Matplotlib và khởi động máy chủ; chưa xác nhận bố cục CSS/pixel bằng trình duyệt hoặc chạy trên Windows.
- Nội dung và bố cục Word được kiểm tra riêng với phạm vi nêu ở mục 4; kiểm thử nút tải không thay cho việc kiểm tra báo cáo. Bản render kiểm tra có 50 trang; số trang khi mở bằng Word trên Windows có thể thay đổi theo font và phần mềm.
- Đã thực thi code cell notebook 09 bằng Python; chưa chạy lại toàn bộ pipeline notebook 00–08 và chưa thao tác Jupyter UI. Các dòng PASS lịch sử của bản nền không thay thế cho những kiểm tra này.
- 25 biểu đồ giữ định nghĩa notebook 07; không đồng nghĩa có 25 loại hình vẽ khác nhau.

Warning `missing ScriptRunContext` hoặc `No runtime found` có thể xuất hiện khi import/chạy ứng dụng trong bộ kiểm thử ngoài phiên Streamlit thông thường. Kết quả đạt được xác định từ exit code, các assertion và việc không có exception của ứng dụng, không dựa vào việc log hoàn toàn trống.
