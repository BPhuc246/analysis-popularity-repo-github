# Rà soát tính di chuyển của project — 12/12/2026

## Phạm vi kiểm tra

Đã kiểm tra các tệp Markdown, mã Python, cell nguồn và output notebook, JSON cấu hình/manifest, TOML và văn bản trong tài liệu Word của bản ZIP đầu vào.

## Kết quả và xử lý

| Vị trí | Phát hiện | Xử lý |
|---|---|---|
| `README.md` | Hai lệnh gọi Python bằng đường dẫn tuyệt đối đến môi trường riêng của một thành viên. | Thay bằng `.venv` tương đối trong `analysis`, thêm hướng dẫn cho môi trường đã kích hoạt và Linux/macOS. |
| `DEMO.md` | Hướng dẫn mở notebook để demo; chưa phản ánh cách sử dụng Dashboard hiện tại. | Viết lại kịch bản trực tiếp trên giao diện, giải thích bộ lọc và phạm vi dữ liệu. |
| `KIEM_THU.md`, `CHANGELOG.md` | Nội dung lịch sử chưa đồng bộ với Dashboard và báo cáo mới. | Tách nguồn gốc bản nền khỏi kết quả kiểm thử hiện tại; cập nhật theo log của bản bàn giao. |
| Mã Python và cell nguồn notebook của bản đầu vào | Không có đường dẫn tuyệt đối buộc dùng một máy cá nhân. Dashboard tìm root theo vị trí file; notebook tìm root từ thư mục đang chạy và các thư mục cha. | Giữ cơ chế này; tài liệu chỉ rõ chạy từ `analysis`. |
| `Huong_dan_thanh_vien_EDA.docx` của bản đầu vào | Không tìm thấy đường dẫn máy cá nhân trong văn bản. | Giữ tài liệu gốc làm nguồn đối chiếu. |
| `data/processed/preprocessing_manifest.json` | `normalize_dir` và `encode_dir` ghi vị trí lịch sử của bước preprocessing upstream. | Giữ nguyên metadata nguồn. Ứng dụng không dùng hai trường này để tìm file. |
| Output đã lưu của `src/00_config.ipynb` | In lại hai trường lịch sử của manifest. | Giữ như bằng chứng đầu vào, không biến thành hướng dẫn chạy. |

## Quy ước sau sửa

1. Lệnh cài đặt, mở Dashboard, chạy kiểm thử và tạo báo cáo đều dùng đường dẫn tương đối từ `analysis`.
2. Người dùng có thể đặt repository ở vị trí bất kỳ mà không sửa lệnh trong README.
3. Môi trường ảo có thể tái tạo từ `requirements.txt`; `.venv` không được đưa vào gói bàn giao/Git.
4. Metadata xuất xứ được giữ nguyên để không làm sai dấu vết dữ liệu. Chúng khác với cấu hình hoặc lệnh thực thi.
5. Khi nhận gói có thư mục `analysis`, cần đặt các nội dung vào đúng module `analysis` hiện có, để file chạy là `analysis/dashboard/app.py`.

Lần rà soát này không đổi vị trí file trên máy Windows của thành viên và không thực hiện thao tác Git. Các hướng dẫn được chuẩn bị để dùng chung trong repository của nhóm.
