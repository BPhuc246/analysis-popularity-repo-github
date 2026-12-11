# Kiểm thử kỹ thuật
- Nguồn: models.rar của nhóm; giữ nguyên bytes của data/github_features.csv (11.926 dòng, 32 cột).
- Notebook 01: chạy trên toàn bộ dữ liệu, Train 9.540 / Test 2.386; kiểm tra cột cấm và biểu đồ.
- Kiểm thử quy trình 01–05: tập con 450 repository thật lấy ngẫu nhiên seed 13, bật cả hai mô hình bổ sung chỉ trong bản kiểm thử. 11 estimator (10 ứng viên + Dummy), 5-fold, 35 biểu đồ, Top 5 refit, reload và dự đoán thành công. Không dùng kết quả đó cho báo cáo đồ án.
- Sau kiểm thử đã đồng nhất công thức gap trong chọn tham số và bổ sung model card chứa chỉ số Holdout; kiểm thử riêng hàm chọn tham số trên 11 bảng grid và lưu/nạp card mới, dự đoán một dict. Kiểm tra cú pháp mọi cell bản cuối.
- Môi trường kiểm thử Linux/Python 3.13.5; chưa chạy full training 11.926 repo hoặc cài trên Windows/Python 3.12.10. Widget chưa kiểm thử do thiếu ipywidgets ở môi trường kiểm thử; đường dự đoán bằng hàm đã chạy được. Learning curve tùy chọn chưa chạy. Không khẳng định đạt mục tiêu R²/MAE/gap.
- Không có feature_manifest.json chính thức; dùng schema CSV và hướng dẫn nhóm.
