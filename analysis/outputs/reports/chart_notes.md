# Ghi chú 25 biểu đồ (câu hỏi, dữ liệu, cách đọc, nhận xét tự sinh, giới hạn, syntax)

## 01. Histogram — `01_histogram_stars.png`
*Họ trực quan:* Độ phân bố-độ trải

- **Câu hỏi:** Stars tập trung ở khoảng nào?
- **Dữ liệu/biến:** star_count (raw), cắt tại P99 để hiển thị
- **Vì sao chọn:** Histogram thể hiện hình dạng phân phối của một biến số liên tục.
- **Cách đọc:** Trục X: số stars; Y: số repo; đường đỏ đứt là median; cột cuối gộp mọi giá trị > P99.
- **Nhận xét (tính từ dữ liệu):**
  - Median = 1,713 stars; mean = 4,670.5 stars.
  - 1.0% repo vượt P99 (53,853 stars).
- **Giới hạn:** Cắt P99 làm mất đuôi khi hiển thị; số liệu đầy đủ vẫn dùng trong thống kê.
- **Syntax Matplotlib:** `ax.hist(s.clip(upper=p99), bins=50, edgecolor='white')`

## 02. KDE / Density — `02_kde_log_stars.png`
*Họ trực quan:* Độ phân bố-độ trải

- **Câu hỏi:** Phân phối log(1 + stars) có một hay nhiều đỉnh?
- **Dữ liệu/biến:** log1p(star_count), mẫu tối đa 2 000 điểm
- **Vì sao chọn:** KDE cho hình dạng phân phối mượt, không phụ thuộc cỡ bin.
- **Cách đọc:** Trục X: log(1 + stars); Y: mật độ; đỉnh là vùng giá trị phổ biến.
- **Nhận xét (tính từ dữ liệu):**
  - Số đỉnh rõ trên mẫu 2,000 điểm: 1 (tại log1p ≈ 6.95).
- **Giới hạn:** Kết quả phụ thuộc bandwidth; số đỉnh là ước lượng.
- **Syntax Matplotlib:** `xs.plot.kde(ax=ax); find_peaks(gaussian_kde(xs)(grid), prominence=0.02*max)`

## 03. Box plot — `03_boxplot_log_stars.png`
*Họ trực quan:* Độ phân bố-độ trải

- **Câu hỏi:** Median, IQR và ngoại lệ của stars là gì?
- **Dữ liệu/biến:** log1p(star_count)
- **Vì sao chọn:** Box plot tóm tắt median, IQR và điểm ngoài trong một hình.
- **Cách đọc:** Vạch giữa là median; hộp là Q1-Q3; điểm ngoài nằm ngoài 1.5×IQR.
- **Nhận xét (tính từ dữ liệu):**
  - Median ≈ 1,713 stars; IQR (log) từ 1,065 đến 3,487 stars.
  - 3.7% điểm nằm ngoài hàng rào IQR (chỉ để kiểm tra, không loại bỏ).
- **Giới hạn:** Quy tắc IQR chỉ là sàng lọc; repo nổi bật có thể hợp lệ.
- **Syntax Matplotlib:** `ax.boxplot(x, vert=False)`

## 04. Violin plot — `04_violin_by_language.png`
*Họ trực quan:* Độ phân bố-độ trải

- **Câu hỏi:** Hình dạng phân phối stars có khác giữa các ngôn ngữ?
- **Dữ liệu/biến:** log1p(star_count) theo language_group, nhóm n ≥ 30
- **Vì sao chọn:** Violin cho thấy hình dạng mật độ, không chỉ median.
- **Cách đọc:** Bề rộng là mật độ ước lượng; đường trong là median; nhãn có n mỗi nhóm.
- **Nhận xét (tính từ dữ liệu):**
  - Median log1p cao nhất: TypeScript (7.57); thấp nhất: C++ (7.22).
  - Chỉ tính các ngôn ngữ có n ≥ 30.
- **Giới hạn:** Chỉ nhóm đủ mẫu; violin nhạy với cỡ mẫu.
- **Syntax Matplotlib:** `ax.violinplot(groups, showmedians=True)`

## 05. ECDF — `05_ecdf_stars_forks.png`
*Họ trực quan:* Độ phân bố-độ trải

- **Câu hỏi:** Bao nhiêu % repo có stars không vượt một ngưỡng?
- **Dữ liệu/biến:** star_count và forks_count (raw)
- **Vì sao chọn:** ECDF cho đọc percentile trực tiếp và so sánh hai phân phối.
- **Cách đọc:** Tại x, trục Y là tỷ lệ repo có giá trị ≤ x.
- **Nhận xét (tính từ dữ liệu):**
  - 0.0% repo có ≤ 10 stars; 0.0% có ≤ 100 stars; 21.3% có ≤ 1 000 stars.
  - 1.0% repo có ≤ 10 forks.
- **Giới hạn:** Thang symlog khó đọc chính xác ở giá trị lớn.
- **Syntax Matplotlib:** `ax.step(sorted_x, np.arange(1,n+1)/n, where='post')`

## 06. Scatter plot — `06_scatter_size_vs_stars.png`
*Họ trực quan:* Tương quan

- **Câu hỏi:** Kích thước repo và stars có đi cùng nhau không?
- **Dữ liệu/biến:** log1p(size_kb) và log1p(star_count); lấy mẫu để vẽ
- **Vì sao chọn:** Scatter cho thấy xu hướng và độ rải của cặp biến số.
- **Cách đọc:** Mỗi chấm là một repo; đám mây rộng là quan hệ yếu.
- **Nhận xét (tính từ dữ liệu):**
  - Spearman ρ (size_kb, stars) trên toàn bộ 11,926 repo = 0.153.
  - Điểm được lấy mẫu ngẫu nhiên để vẽ; hệ số tính trên toàn bộ dữ liệu.
- **Giới hạn:** Tương quan không phải nhân quả; hệ số tính trên toàn bộ dữ liệu.
- **Syntax Matplotlib:** `ax.scatter(np.log1p(size), np.log1p(stars), alpha=.25, s=12)`

## 07. Correlation heatmap — `07_correlation_heatmap.png`
*Họ trực quan:* Tương quan

- **Câu hỏi:** Cặp biến số nào tương quan mạnh hoặc yếu?
- **Dữ liệu/biến:** Các biến số phân tích (không có ID); Spearman
- **Vì sao chọn:** Ma trận màu tóm tắt nhiều cặp biến cùng lúc.
- **Cách đọc:** Màu từ −1 (đỏ/xanh tùy thang) đến +1; số trong ô là hệ số.
- **Nhận xét (tính từ dữ liệu):**
  - Tương quan mạnh nhất với stars (|ρ|): forks_count (ρ = 0.72).
- **Giới hạn:** Chỉ mô tả quan hệ thống kê; xem thêm Pearson trong bảng.
- **Syntax Matplotlib:** `corr = m.corr(method='spearman'); ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')`

## 08. Hexbin — `08_hexbin_size_stars.png`
*Họ trực quan:* Tương quan

- **Câu hỏi:** Mật độ repo theo kích thước và stars nằm ở vùng nào?
- **Dữ liệu/biến:** log1p(size_kb), log1p(star_count)
- **Vì sao chọn:** Hexbin giảm chồng điểm khi số quan sát lớn.
- **Cách đọc:** Ô càng sáng càng nhiều repo (thang log).
- **Nhận xét (tính từ dữ liệu):**
  - Spearman ρ = 0.153 trên 11,926 repo; 725 ô có ít nhất 1 repo.
  - Trục log1p được dùng để nhìn rõ vùng mật độ cao; giá trị gốc không đổi.
- **Giới hạn:** Kích thước ô ảnh hưởng cách nhìn; giá trị gốc không đổi.
- **Syntax Matplotlib:** `ax.hexbin(x, y, gridsize=35, mincnt=1, bins='log')`

## 09. 2D histogram — `09_hist2d_stars_forks.png`
*Họ trực quan:* Tương quan

- **Câu hỏi:** Stars và forks cùng tập trung ở vùng nào?
- **Dữ liệu/biến:** log1p(star_count), log1p(forks_count)
- **Vì sao chọn:** Histogram 2D thể hiện mật độ đồng thời của hai biến.
- **Cách đọc:** Màu là số repo trong mỗi ô.
- **Nhận xét (tính từ dữ liệu):**
  - Spearman ρ (stars, forks) = 0.725 trên 11,926 repo.
  - Ô sáng nhất là vùng có nhiều repo nhất.
- **Giới hạn:** Phụ thuộc số bin.
- **Syntax Matplotlib:** `ax.hist2d(x, y, bins=35, cmin=1)`

## 10. Joint marginal plot — `10_joint_stars_forks.png`
*Họ trực quan:* Tương quan

- **Câu hỏi:** Stars-forks liên hệ ra sao và từng biến phân phối thế nào?
- **Dữ liệu/biến:** log1p(star_count), log1p(forks_count)
- **Vì sao chọn:** Kết hợp quan hệ cặp và phân phối biên trong một hình.
- **Cách đọc:** Giữa là scatter; trên và phải là histogram biên.
- **Nhận xét (tính từ dữ liệu):**
  - Spearman ρ = 0.725; biên trên cho thấy stars lệch phải, biên phải cho forks.
- **Giới hạn:** Chỉ hai biến một lúc.
- **Syntax Matplotlib:** `gs = fig.add_gridspec(2,2, width_ratios=(4,1), height_ratios=(1,4))`

## 11. Bar chart — `11_bar_language_count.png`
*Họ trực quan:* So sánh

- **Câu hỏi:** Ngôn ngữ nào có nhiều repo nhất?
- **Dữ liệu/biến:** language_group (gộp nhóm hiếm)
- **Vì sao chọn:** Bar cho so sánh số lượng giữa các nhóm danh mục.
- **Cách đọc:** Sắp xếp giảm dần; số trên thanh là số repo.
- **Nhận xét (tính từ dữ liệu):**
  - Ngôn ngữ đứng đầu: Python (3,831 repo, 32.1% tổng).
  - Top 10 chiếm 85.4% tổng repo.
- **Giới hạn:** Đếm số repo, không đo popularity.
- **Syntax Matplotlib:** `ax.barh(vc.index, vc.values)`

## 12. Grouped bar — `12_grouped_bar_stars_forks.png`
*Họ trực quan:* So sánh

- **Câu hỏi:** Median stars và forks theo ngôn ngữ khác nhau thế nào?
- **Dữ liệu/biến:** median star_count và forks_count theo top ngôn ngữ
- **Vì sao chọn:** Cột cạnh nhau so sánh hai chỉ số cho cùng nhóm.
- **Cách đọc:** Mỗi nhóm có hai cột: stars và forks; thang symlog.
- **Nhận xét (tính từ dữ liệu):**
  - Median stars cao nhất: TypeScript (1,948); median forks của nhóm đó: 208.
  - Thang symlog vì median có thể bằng 0 và hai chỉ số khác độ lớn.
- **Giới hạn:** Hai chỉ số khác độ lớn; đọc thứ hạng, không so độ lớn tuyệt đối.
- **Syntax Matplotlib:** `ax.bar(x - w/2, a, w); ax.bar(x + w/2, b, w); ax.set_yscale('symlog')`

## 13. Boxplot theo nhóm — `13_boxplot_by_language.png`
*Họ trực quan:* So sánh

- **Câu hỏi:** Phân phối stars giữa top ngôn ngữ có khác nhau không?
- **Dữ liệu/biến:** log1p(star_count) theo language_group
- **Vì sao chọn:** So sánh phân phối giữa nhiều nhóm.
- **Cách đọc:** So median, IQR, độ lệch; nhãn có n mỗi nhóm.
- **Nhận xét (tính từ dữ liệu):**
  - Median log1p cao nhất: TypeScript (7.57) với n = 2,312.
  - Ẩn ngoại lệ (showfliers=False) để so sánh thân phân phối.
- **Giới hạn:** Nhóm nhỏ có IQR không ổn định.
- **Syntax Matplotlib:** `ax.boxplot(data, showfliers=False)`

## 14. Lollipop chart — `14_lollipop_top_repos.png`
*Họ trực quan:* So sánh

- **Câu hỏi:** Top 10 repo có nhiều stars nhất là những repo nào?
- **Dữ liệu/biến:** full_name và star_count
- **Vì sao chọn:** Lollipop gọn hơn bar khi nhãn dài.
- **Cách đọc:** Mỗi repo là một điểm ở đầu nét; dài hơn là nhiều stars hơn.
- **Nhận xét (tính từ dữ liệu):**
  - Repo đứng đầu: openclaw/openclaw (393,057 stars).
  - 10 repo này chiếm 5.1% tổng stars của tập.
- **Giới hạn:** Chỉ là đầu bảng xếp hạng.
- **Syntax Matplotlib:** `ax.hlines(names, 0, stars); ax.plot(stars, names, 'o')`

## 15. Point-range plot — `15_pointrange_language.png`
*Họ trực quan:* So sánh

- **Câu hỏi:** Median stars và khoảng Q1-Q3 theo ngôn ngữ ra sao?
- **Dữ liệu/biến:** log1p(star_count): median, Q1, Q3 theo ngôn ngữ
- **Vì sao chọn:** Vừa vị trí trung tâm vừa độ trải trong một hình.
- **Cách đọc:** Chấm là median; thanh là Q1-Q3.
- **Nhận xét (tính từ dữ liệu):**
  - Median log1p cao nhất: TypeScript (7.57).
  - IQR rộng nhất: Jupyter Notebook (1.35 đơn vị log).
- **Giới hạn:** Thanh là IQR, không phải khoảng tin cậy của median.
- **Syntax Matplotlib:** `ax.errorbar(med, y, xerr=[med-q1, q3-med], fmt='o', capsize=3)`

## 16. Pie / Donut — `16_pie_language_share.png`
*Họ trực quan:* So sánh với tổng thể

- **Câu hỏi:** Tỷ trọng top ngôn ngữ trong toàn bộ tập là bao nhiêu?
- **Dữ liệu/biến:** top 5 language_group + Khác
- **Vì sao chọn:** Pie thể hiện tỷ trọng của một toàn thể với ít nhóm.
- **Cách đọc:** Mỗi lát là một phần của tổng; nhãn có phần trăm.
- **Nhận xét (tính từ dữ liệu):**
  - Nhóm lớn nhất: Python (32.1%).
  - Nhóm 'Khác' gồm 15 ngôn ngữ còn lại và nhóm hiếm.
- **Giới hạn:** Khó so sánh lát nhỏ; chỉ dùng khi ít nhóm.
- **Syntax Matplotlib:** `ax.pie(vals, labels=labs, autopct='%1.1f%%', wedgeprops=dict(width=.45))`

## 17. Waffle chart — `17_waffle_wiki_share.png`
*Họ trực quan:* So sánh với tổng thể

- **Câu hỏi:** Tỷ lệ repo bật Wiki so với tổng là bao nhiêu?
- **Dữ liệu/biến:** has_wiki (TRUE/FALSE)
- **Vì sao chọn:** Waffle biểu diễn tỷ trọng bằng 100 ô, dễ hiểu với người không quen đọc tỷ lệ.
- **Cách đọc:** Mỗi ô ≈ 1%; ô màu là nhóm có Wiki.
- **Nhận xét (tính từ dữ liệu):**
  - 61.2% repo bật Wiki (n = 11,926); làm tròn thành 61 ô.
- **Giới hạn:** Chỉ thể hiện tỷ trọng, không thể hiện quy mô tuyệt đối.
- **Syntax Matplotlib:** `ax.add_patch(Rectangle((c, 9-r), .9, .9, color=...)) cho 100 ô`

## 18. 100% stacked bar — `18_100pct_wiki_by_language.png`
*Họ trực quan:* So sánh với tổng thể

- **Câu hỏi:** Trong từng ngôn ngữ, tỷ lệ repo có Wiki là bao nhiêu?
- **Dữ liệu/biến:** language_group × has_wiki, chuẩn hóa theo hàng
- **Vì sao chọn:** So sánh tỷ lệ trong nhóm, không phải quy mô mẫu.
- **Cách đọc:** Mỗi cột tổng 100%; so đoạn 'Có Wiki' giữa các cột.
- **Nhận xét (tính từ dữ liệu):**
  - Tỷ lệ có Wiki cao nhất: (thiếu) (72.3%).
- **Giới hạn:** Không cho biết cỡ mẫu từng nhóm; xem bảng đếm.
- **Syntax Matplotlib:** `tab = pd.crosstab(lang, wiki, normalize='index')`

## 19. Pareto chart — `19_pareto_language.png`
*Họ trực quan:* So sánh với tổng thể

- **Câu hỏi:** Một số ngôn ngữ chiếm bao nhiêu phần trăm tổng repo?
- **Dữ liệu/biến:** Đếm language_group và tỷ lệ tích lũy
- **Vì sao chọn:** Pareto cho thấy nhóm nào chiếm phần lớn tổng thể.
- **Cách đọc:** Cột là số repo; đường là % tích lũy.
- **Nhận xét (tính từ dữ liệu):**
  - 12 nhóm đầu chiếm 90.9% tổng.
  - Cần 8 nhóm (kể cả nhóm 'Khác') để đạt 80% tổng repo.
- **Giới hạn:** Phụ thuộc cách gộp nhóm hiếm.
- **Syntax Matplotlib:** `cum = vc.head(12).cumsum()/total*100; ax2 = ax.twinx(); ax2.plot(cum)`

## 20. Reference-line comparison — `20_reference_line_median.png`
*Họ trực quan:* So sánh với tổng thể

- **Câu hỏi:** Median stars của mỗi ngôn ngữ cao hơn hay thấp hơn median toàn bộ?
- **Dữ liệu/biến:** median star_count theo ngôn ngữ (n ≥ 30) và median toàn bộ
- **Vì sao chọn:** Đường tham chiếu cho baseline tổng thể.
- **Cách đọc:** Đường đỏ đứt là median toàn bộ; thanh vượt đường là cao hơn.
- **Nhận xét (tính từ dữ liệu):**
  - 5/10 ngôn ngữ có median cao hơn median toàn bộ (1,713 stars).
  - Cao nhất: TypeScript (1,948 stars).
- **Giới hạn:** Median nhóm nhỏ không ổn định.
- **Syntax Matplotlib:** `ax.axvline(base, ls='--', color='red')`

## 21. Line plot theo năm tạo — `21_line_repos_per_year.png`
*Họ trực quan:* Tiến triển

- **Câu hỏi:** Số repo được tạo mỗi năm thay đổi thế nào?
- **Dữ liệu/biến:** created_at → created_year; đếm repo
- **Vì sao chọn:** Line thể hiện xu hướng qua năm rời rạc.
- **Cách đọc:** Mỗi điểm là số repo được tạo trong năm.
- **Nhận xét (tính từ dữ liệu):**
  - Năm có nhiều repo nhất trong dữ liệu: 2025 (3,986 repo).
  - Năm cuối (2026) có 2,956 repo; năm cuối có thể chưa đủ dữ liệu.
- **Giới hạn:** Snapshot: chỉ repo còn tồn tại; năm cuối có thể chưa đủ.
- **Syntax Matplotlib:** `ax.plot(years, counts, marker='o')`

## 22. Area plot — `22_area_language_by_year.png`
*Họ trực quan:* Tiến triển

- **Câu hỏi:** Cơ cấu top ngôn ngữ theo năm tạo thay đổi thế nào?
- **Dữ liệu/biến:** created_year × 5 ngôn ngữ chính
- **Vì sao chọn:** Vùng chồng thể hiện thành phần theo thời gian.
- **Cách đọc:** Chiều cao vùng là số repo; màu là ngôn ngữ.
- **Nhận xét (tính từ dữ liệu):**
  - Ngôn ngữ chiếm tỷ trọng lớn nhất trong 5 nhóm: Python (44.9% số repo của 5 nhóm).
- **Giới hạn:** Cohort theo năm tạo, không phải lịch sử stars.
- **Syntax Matplotlib:** `ax.stackplot(years, tab.T.values, labels=langs, alpha=.85)`

## 23. Step plot — `23_step_cumulative_share.png`
*Họ trực quan:* Tiến triển

- **Câu hỏi:** Tỷ lệ repo tích lũy đến mỗi năm tạo là bao nhiêu?
- **Dữ liệu/biến:** created_year và tỷ lệ tích lũy
- **Vì sao chọn:** Bậc thang phù hợp dữ liệu rời rạc theo năm.
- **Cách đọc:** Đọc tỷ lệ tích lũy đến mỗi năm.
- **Nhận xét (tính từ dữ liệu):**
  - Đến năm 2025, tỷ lệ tích lũy đạt ≥ 50% tổng repo.
  - Đây là thứ tự năm tạo của repo còn tồn tại trong snapshot, không phải tăng trưởng stars.
- **Giới hạn:** Không phản ánh tăng trưởng stars.
- **Syntax Matplotlib:** `ax.step(years, share, where='post')`

## 24. Stacked bar theo cohort — `24_stacked_cohort_language.png`
*Họ trực quan:* Tiến triển

- **Câu hỏi:** Cơ cấu ngôn ngữ trong từng cohort năm tạo khác nhau thế nào?
- **Dữ liệu/biến:** created_year × 5 ngôn ngữ chính (số lượng)
- **Vì sao chọn:** Cột chồng cho thấy số lượng và thành phần của từng cohort.
- **Cách đọc:** Mỗi cột là một năm; màu là ngôn ngữ.
- **Nhận xét (tính từ dữ liệu):**
  - Cohort lớn nhất: năm 2025 (2,913 repo trong 5 nhóm).
  - Dùng số lượng tuyệt đối; để so tỷ trọng, chuẩn hóa theo cột.
- **Giới hạn:** Số lượng tuyệt đối; cohort có cỡ khác nhau.
- **Syntax Matplotlib:** `ax.bar(years, counts, bottom=bottom, label=lang)`

## 25. Heatmap tháng-năm — `25_heatmap_month_year.png`
*Họ trực quan:* Tiến triển

- **Câu hỏi:** Repo được tạo nhiều vào tháng và năm nào?
- **Dữ liệu/biến:** created_year × created_month, đếm repo
- **Vì sao chọn:** Heatmap cho thấy mật độ theo hai chiều thời gian.
- **Cách đọc:** Ô đậm là nhiều repo; ô trắng là không có repo.
- **Nhận xét (tính từ dữ liệu):**
  - Ô đậm nhất: tháng 12/2023 với 334 repo.
  - Ô trống có nghĩa là không có repo nào được tạo trong tháng đó trong dữ liệu.
- **Giới hạn:** Không phân biệt được năm hiện tại chưa đầy đủ.
- **Syntax Matplotlib:** `ax.imshow(pd.crosstab(year, month).values, aspect='auto', cmap='Blues')`
