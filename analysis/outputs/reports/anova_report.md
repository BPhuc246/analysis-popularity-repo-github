# Báo cáo ANOVA (tự sinh từ kết quả tính toán)

H0: trung bình của biến kết quả bằng nhau giữa các nhóm. Alpha = 0.05; nhóm n ≥ 30.
Mức ý nghĩa được hiệu chỉnh Holm trên toàn bộ kiểm định. Kết quả không chứng minh nhân quả.

| Biến kết quả | Nhóm | k | n | Levene p | Kiểm định chính | F | p | p (Holm) | η² | Kết luận |
|---|---|---|---|---|---|---|---|---|---|---|
| log_stars | language_group | 20 | 11,504 | 2.1e-05 | Welch | 6.28 | 1.4e-15 | 1.3e-14 | 0.0092 | khác biệt sau Holm |
| log_stars | license_group | 10 | 11,775 | 2.3e-17 | Welch | 24.32 | 9.5e-35 | 1.2e-33 | 0.0152 | khác biệt sau Holm |
| log_stars | has_wiki | 2 | 11,926 | 0.0012 | Welch | 11.33 | 0.00077 | 0.0046 | 0.0010 | khác biệt sau Holm |
| log_stars | has_issues | 2 | 11,926 | 0.45 | ANOVA cổ điển | 0.37 | 0.54 | 0.79 | 0.0000 | chưa đủ bằng chứng |
| log_stars | created_year | 4 | 11,926 | 0.012 | Welch | 102.92 | 3.5e-64 | 5.2e-63 | 0.0263 | khác biệt sau Holm |
| log_forks | language_group | 20 | 11,504 | 9.9e-06 | Welch | 16.60 | 4e-48 | 5.5e-47 | 0.0248 | khác biệt sau Holm |
| log_forks | license_group | 10 | 11,775 | 0.00057 | Welch | 15.81 | 6.4e-23 | 7e-22 | 0.0105 | khác biệt sau Holm |
| log_forks | has_wiki | 2 | 11,926 | 0.043 | Welch | 0.72 | 0.4 | 0.79 | 0.0001 | chưa đủ bằng chứng |
| log_forks | has_issues | 2 | 11,926 | 0.028 | Welch | 2.80 | 0.096 | 0.38 | 0.0003 | chưa đủ bằng chứng |
| log_forks | created_year | 4 | 11,926 | 4.3e-05 | Welch | 46.19 | 2.4e-29 | 2.9e-28 | 0.0124 | khác biệt sau Holm |
| star_count | language_group | 20 | 11,504 | 0.0016 | Welch | 7.05 | 4e-18 | 4e-17 | 0.0040 | khác biệt sau Holm |
| star_count | license_group | 10 | 11,775 | 4.2e-07 | Welch | 8.34 | 1.2e-11 | 9.4e-11 | 0.0045 | khác biệt sau Holm |
| star_count | has_wiki | 2 | 11,926 | 0.028 | Welch | 4.71 | 0.03 | 0.15 | 0.0004 | chưa đủ bằng chứng |
| star_count | has_issues | 2 | 11,926 | 0.013 | Welch | 1.59 | 0.21 | 0.62 | 0.0005 | chưa đủ bằng chứng |
| star_count | created_year | 4 | 11,926 | 1.2e-07 | Welch | 14.95 | 1.1e-09 | 7.9e-09 | 0.0044 | khác biệt sau Holm |

## Ghi chú giả định

- Stars và forks lệch phải mạnh; kiểm định trên log1p là chính, raw là kiểm tra độ nhạy.
- Levene (center=median) quyết định dùng ANOVA cổ điển hay Welch; hậu kiểm tương ứng.
- Kết quả hai nhóm (Wiki, Issues) tương đương t-test; p-value được ghi cùng bảng.
- Khác biệt thống kê không cho biết khác biệt thực tế lớn đến đâu; xem eta² và median.
