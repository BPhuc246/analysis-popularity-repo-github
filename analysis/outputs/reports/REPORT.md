# Báo cáo EDA — tóm tắt từ dữ liệu

Bản Word đầy đủ: `outputs/reports/eda.docx`. Tái tạo: `python generate_eda_report.py` từ thư mục `analysis`. Báo cáo toàn mẫu; bộ lọc Dashboard không thay đổi file Word.

## Quy mô và target

Raw có 12.000 dòng; clean/features có 11.926 repository, cùng tập `repo_id` duy nhất. Giữ lại 99,38% mẫu. Manifest ghi 74 trường hợp not_found; raw không đủ cột để kiểm chứng lý do từng trường hợp.

Popularity bằng trung bình rank phần trăm của stars và forks (tie method average). Median 0,4832, mean 0,5000; mean gần 0,5 là tính chất của rank. Đây không phải xác suất thành công. Không xếp hạng lại target sau bộ lọc.

## Trung tâm, phân tán và hình dạng

Stars median 1.713, mean 4.670,53. Dung lượng median 13.565 KB, mean 107.233,12 KB, skewness 41,12. Đuôi phải làm mean lớn hơn median; đọc đồng thời SD, IQR và ngoại lệ. Log1p nén đuôi; không loại repo chỉ vì giá trị lớn.

## Tương quan và khác biệt nhóm

subscribers_count có |Spearman| lớn nhất trong danh sách đặc trưng: 0,611. Đây là liên hệ quan sát, không là nhân quả. Stars/forks cấu thành target nên không xem như yếu tố giải thích độc lập.

ANOVA trên 8.533 repo thuộc năm nhóm ngôn ngữ đông nhất: F = 15,885, p = 5,838e-13; eta² = 0,007395 (0,740% biến thiên). Levene p = 0,0623; Welch p = 4,385e-13. Hiệu ứng nhỏ; chưa hậu kiểm từng cặp, và độc lập theo owner chưa được xác nhận.

## Chủ đề và gom nhóm

11.797/11.926 repo có topic; 18.401 nhãn khác nhau, 83.886 cặp repo–topic. Các nhóm đa nhãn chồng lấn nên tỷ lệ không cộng thành 100%. So sánh theo năm là cohort tại snapshot.

K-means trên tuổi, số topic, commit 90 ngày và dung lượng, sau log1p + StandardScaler, chọn K = 2 trong dải 2–6. Silhouette 0,2859; PCA hai chiều giữ 67,96% phương sai. Target không tham gia fit; nhãn cụm chỉ mô tả cấu hình.

## Giới hạn cần nói khi demo

- Mẫu có stars tối thiểu 612, không đại diện toàn GitHub.
- Enrichment muộn hơn snapshot target khoảng 45,08 ngày; cần thống nhất mốc đo khi Modeling.
- 34,19% repo thuộc owner có nhiều repo; không mặc định quan sát độc lập.
- Các ma trận sparse thiếu khóa dòng: chỉ dùng tần suất cột/toàn mẫu, không nối với target theo vị trí.
- Các file scaler được fit toàn mẫu cho EDA; mô hình cần fit preprocessing trong từng fold train.
- Dữ liệu không có chuỗi stars lặp theo repo: đường theo năm không phải tăng trưởng lịch sử.
- Bộ 25 hình giữ notebook 07, gồm năm dạng chính; không tương đương 25 kiểu đồ họa khác nhau.

## Minh chứng và tái lập

Số liệu chi tiết: `outputs/tables/report/`. Hình: `outputs/figures/report/`. Kiểm tra nguồn: `outputs/reports/report_metrics.json`. Dashboard có mục đích, chú thích, diễn giải số liệu và cú pháp vẽ hiện ngay dưới từng hình; mã đầy đủ có thể mở rộng.
