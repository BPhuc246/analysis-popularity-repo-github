# Phân tích mức độ phổ biến của GitHub Repository

Module EDA của đồ án IE313: thống kê mô tả, trực quan hóa Matplotlib, phân tích chủ đề, tương quan, gom nhóm và ANOVA. Dashboard Streamlit dùng để trình bày trực tiếp; báo cáo Word tổng hợp kết quả trong `outputs/reports/eda.docx`.

## 1. Chọn đúng thư mục làm việc

Các lệnh dưới đây chạy **bên trong thư mục `analysis`**. Nếu terminal đang ở thư mục gốc của repository, chạy trước:

```powershell
cd analysis
```

Nếu terminal đã ở `analysis`, dùng ngay các lệnh cài đặt bên dưới. Các đường dẫn đều tương đối, nên project chạy được tại bất kỳ vị trí nào sau khi clone hoặc giải nén.

Nếu cập nhật từ một gói ZIP có thư mục `analysis`, chép nội dung của thư mục đó vào `analysis` hiện có. Vị trí file khởi chạy cần là `analysis/dashboard/app.py`.

## 2. Cài đặt và mở Dashboard trên Windows

Yêu cầu có Python; phiên bản tham chiếu của lần kiểm thử này là Python 3.12. Tạo môi trường riêng trong module:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Cách gọi Python trực tiếp trong `.venv` không yêu cầu chạy script kích hoạt môi trường. Mở **Local URL** mà Streamlit in trong terminal, thường là `http://localhost:8501`. Giữ terminal hoạt động trong buổi demo; nhấn `Ctrl+C` để dừng.

Nếu đã kích hoạt một môi trường Python có đủ dependencies, có thể dùng:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

### Linux hoặc macOS

Từ cùng thư mục `analysis`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard/app.py
```

## 3. Tạo lại báo cáo Word

```powershell
.\.venv\Scripts\python.exe generate_eda_report.py
```

Trên Linux/macOS:

```bash
.venv/bin/python generate_eda_report.py
```

Kết quả chính là **`outputs/reports/eda.docx`**. Đóng file Word đang mở trước khi tạo lại trên Windows để tránh lỗi file bị khóa. Báo cáo sử dụng dữ liệu trong project, trình bày số liệu, biểu đồ, diễn giải và giới hạn phân tích.

## 4. Nội dung Dashboard

| Mục | Phạm vi và nội dung |
|---|---|
| Tổng quan | Số repo, trung vị popularity, độ phủ topic, phân phối và ngôn ngữ; cập nhật theo bộ lọc. |
| Chất lượng | Raw/clean/features nguyên bản, giá trị thiếu và độ phủ dữ liệu; ghi rõ toàn mẫu. |
| Thống kê & chuẩn hóa | Thống kê và histogram/boxplot theo bộ lọc; đối chiếu file chuẩn hóa cung cấp sẵn ở phạm vi toàn mẫu. |
| 25 biểu đồ | 25 biểu đồ của notebook 07, chia năm nhóm; vẽ lại từ dữ liệu đang lọc. |
| Chủ đề & văn bản | Topic JSON gốc theo bộ lọc; so sánh độ phủ giữa cohort năm; TF-IDF/One-hot toàn mẫu được ghi nhãn riêng. |
| Tương quan | Pearson, Spearman và heatmap; loại thiếu theo từng cặp và hiển thị số quan sát phù hợp. |
| Gom nhóm & ANOVA | ANOVA/Welch theo bộ lọc; K-means có lựa chọn toàn mẫu hoặc mẫu đang lọc. |
| Kết luận | Phát hiện, hạn chế, báo cáo tổng hợp và báo cáo Word khi đã được tạo. |

Mỗi biểu đồ cần đọc được ngay **mục đích, số liệu, giải thích, chú thích phạm vi/đơn vị và cú pháp vẽ**. Cú pháp rút gọn nằm dưới biểu đồ; mã đầy đủ có thể mở để đối chiếu. Xem [DEMO.md](DEMO.md) để tập trình bày.

## 5. Tái lập các notebook EDA

Nếu muốn chạy lại pipeline notebook, mở `src/` trong VS Code với Python/Jupyter, chọn Python của môi trường vừa cài, rồi **Run All lần lượt từ notebook 00 đến 09**. Giữ thứ tự vì các notebook sau có thể đọc bảng được tạo ở bước trước.

Notebook **09_summary** gọi `generate_eda_report.py` bằng cùng Python với kernel hiện tại. Generator tạo `outputs/reports/eda.docx` và `outputs/reports/REPORT.md`; notebook đọc lại bản Markdown bằng UTF-8 để hiển thị, không ghi đè báo cáo bằng phần tóm tắt cũ. Chọn kernel của môi trường đã cài đầy đủ `requirements.txt` trước khi chạy notebook này.

Cũng có thể mở Jupyter từ thư mục `analysis`:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook src
```

Các notebook đọc dữ liệu có sẵn trong `data/` và ghi kết quả EDA vào `outputs/`. Bộ file preprocessing đã cung cấp là dữ liệu đầu vào để đối chiếu; việc tái tạo feature upstream không thuộc lệnh chạy Dashboard.

## 6. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_dashboard_demo.py -v
```

Trên Linux/macOS, thay phần gọi Python bằng `.venv/bin/python`. Kết quả và giới hạn kiểm thử của bản bàn giao được ghi trong [KIEM_THU.md](KIEM_THU.md). AppTest kiểm tra logic và widget; không thay thế việc xem bố cục trên trình duyệt của máy trình bày.

## 7. Các file chính

| Đường dẫn tương đối trong `analysis` | Vai trò |
|---|---|
| `dashboard/app.py` | Ứng dụng Streamlit. |
| `generate_eda_report.py` | Tạo lại báo cáo Word. |
| `requirements.txt` | Dependencies Python của module. |
| `src/00_config.ipynb` … `src/09_summary.ipynb` | Pipeline notebook EDA. |
| `data/raw/` | Dữ liệu raw được cung cấp. |
| `data/processed/` | Clean, features, manifest, các file biến đổi và mã hóa. |
| `outputs/figures/` | Biểu đồ đã xuất. |
| `outputs/tables/` | Bảng thống kê và kiểm định. |
| `outputs/reports/eda.docx` | Báo cáo EDA Word để bàn giao. |
| `outputs/reports/REPORT.md` | Báo cáo Markdown do generator dựng; notebook 09 gọi generator và hiển thị lại. |
| `tests/` | Kiểm thử Dashboard. |

## 8. Quy ước và giới hạn phân tích

- Nối clean/features bằng `repo_id` có kiểm tra khóa; giữ nguyên target khi lọc.
- Popularity là trung bình thứ hạng phần trăm của stars và forks trong mẫu. Stars/forks là thành phần target, không phải bằng chứng độc lập về yếu tố giải thích target.
- Mẫu có điều kiện chọn và các trường có thời điểm đo khác nhau; không tự suy rộng kết quả cho toàn GitHub hoặc kết luận nhân quả.
- Các đường theo năm và độ phủ topic theo năm là so sánh cohort tại snapshot, không phải lịch sử tăng trưởng của cùng repository.
- File chuẩn hóa cung cấp sẵn được fit toàn mẫu cho EDA. Khi Modeling cần fit preprocessing trong từng fold; không dùng trực tiếp chúng để đánh giá CV/holdout.
- Sparse matrix thiếu metadata khóa dòng: chỉ phân tích tổng hợp theo cột, không ghép hàng với target theo vị trí.
- Bộ 25 biểu đồ giữ nội dung notebook 07. **25 biểu đồ không đồng nghĩa 25 loại hình vẽ khác nhau**; yêu cầu đa dạng loại biểu đồ cần được đối chiếu riêng với tiêu chí môn học.
- Các trường đường dẫn trong `preprocessing_manifest.json` là thông tin lịch sử của bước preprocessing. Chúng không phải lệnh chạy và không được Dashboard dùng để tìm dữ liệu. Xem [PORTABILITY_AUDIT.md](PORTABILITY_AUDIT.md).

Khi đưa module vào repository, giữ dữ liệu/đầu ra cần tái lập và báo cáo bàn giao theo quy ước của nhóm; môi trường `.venv`, cache và file khóa tạm được loại bằng `.gitignore`.
