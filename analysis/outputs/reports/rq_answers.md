# Trả lời các câu hỏi nghiên cứu RQ1-RQ6 (tự sinh từ kết quả tính toán)

Lưu ý: dữ liệu là snapshot tại collected_at; không suy ra tăng trưởng stars/forks theo thời gian; tương quan và khác biệt nhóm không chứng minh nhân quả.

## RQ1. Phân phối stars/forks lệch ra sao? Có ngoại lệ lớn?

- Median stars = 1,713, mean = 4,670.5; mean lớn hơn median 2,957.5 stars.
- Skewness = 12.55; excess kurtosis = 235.55: phân phối lệch phải mạnh.
- 11.79% repo nằm ngoài hàng rào IQR (chỉ đánh dấu, không loại bỏ).
- 0.0% repo có 0 stars; 78.72% có hơn 1 000 stars.

## RQ2. Thuộc tính số nào liên hệ với stars/forks?

- stars ~ open_issues_count (log1p, n=11,926): Spearman ρ = 0.367 (trung bình), p_Holm = 0.
- stars ~ size_kb (log1p, n=11,926): Spearman ρ = 0.153 (yếu), p_Holm = 1.7e-62.
- stars ~ repo_age_days (log1p, n=11,926): Spearman ρ = -0.119 (yếu), p_Holm = 1.7e-38.
- stars ~ days_since_push (log1p, n=11,704): Spearman ρ = -0.216 (yếu), p_Holm = 2.4e-122.
- stars ~ forks_count (log1p, n=11,926): Spearman ρ = 0.725 (mạnh), p_Holm = 0.

Tương quan là quan hệ thống kê, không phải nhân quả.

## RQ3. Ngôn ngữ, giấy phép, Wiki, Issues có khác biệt về độ phổ biến không?

- language_group (k = 20, n = 11,504): có khác biệt sau hiệu chỉnh Holm; p_Holm = 1.3e-14; η² = 0.0092.
- license_group (k = 10, n = 11,775): có khác biệt sau hiệu chỉnh Holm; p_Holm = 1.2e-33; η² = 0.0152.
- has_wiki (k = 2, n = 11,926): có khác biệt sau hiệu chỉnh Holm; p_Holm = 0.0046; η² = 0.0010.
- has_issues (k = 2, n = 11,926): chưa đủ bằng chứng; p_Holm = 0.79; η² = 0.0000.
- created_year (k = 4, n = 11,926): có khác biệt sau hiệu chỉnh Holm; p_Holm = 5.2e-63; η² = 0.0263 (cohort phản ánh chủ yếu tuổi repo, không phải hiệu quả của năm tạo).

η² nhỏ nghĩa là nhóm giải thích phần rất nhỏ sự biến thiên stars, dù p-value có thể nhỏ.

## RQ4. Một repo nằm ở đâu so với toàn tập?

- Repo có ≥ 10 stars nằm ở khoảng 100.00 phần trăm cao nhất của tập.
- Repo có ≥ 100 stars nằm ở khoảng 100.00 phần trăm cao nhất của tập.
- Repo có ≥ 1,000 stars nằm ở khoảng 78.79 phần trăm cao nhất của tập.
- Repo có ≥ 10,000 stars nằm ở khoảng 8.08 phần trăm cao nhất của tập.
- Median stars = 1,713 ứng với percentile 50.

## RQ5. Cơ cấu repo theo năm tạo và ngôn ngữ thay đổi thế nào?

- Năm có nhiều repo nhất: 2025 (3,986 repo); năm cuối trong dữ liệu: 2026 (2,956 repo, có thể chưa đủ).
- Ngôn ngữ đứng đầu Python: chiếm 33.0% repo tạo đến 2025 và 29.6% repo tạo sau 2025.
- Đây là cohort theo năm tạo của repo còn tồn tại; không phải lịch sử tăng trưởng.

## RQ6. Các nhóm repo có đặc trưng nào giống nhau?

- K-Means tạo 2 cụm (đặc trưng không gồm stars/forks).
- Cụm lớn nhất: cụm 0 chiếm 52.0% repo.
- Cụm có median stars cao nhất: cụm 1 (median = 2,124); đây là mô tả hậu kiểm, chưa đặt tên cụm.

## Giới hạn tổng quát

- Một snapshot; không có lịch sử stars.
- Dữ liệu có thể có repo đã bị xóa hoặc chuyển quyền riêng tư tại thời điểm thu thập.
- Kết luận chỉ đúng với mẫu này.
