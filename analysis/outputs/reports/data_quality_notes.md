# Ghi chú chất lượng dữ liệu (tự sinh từ kết quả kiểm tra)

- Số hàng raw: **11,926**; số repo sau khi bỏ trùng repo_id: **11,926**.
- Số repo có stars và forks hợp lệ (dùng cho phân tích popularity): **11,926**.
- Số hàng có số đếm âm (đã đặt NaN): **0**.
- Số hàng có thứ tự thời gian bất thường (cờ time_order_flag): **3**.
- Số hàng có list hỏng (cờ list_malformed_flag): **0**.

## Kiểm tra không hợp lệ

```
                                           check            column  count
                                           số âm        star_count      0
                                   không phải số        star_count      0
                                           số âm       forks_count      0
                                   không phải số       forks_count      0
                                           số âm open_issues_count      0
                                   không phải số open_issues_count      0
                                           số âm           size_kb      0
                                   không phải số           size_kb      0
                         boolean không nhất quán        has_issues      0
                         boolean không nhất quán          has_wiki      0
                             ngày không đọc được        created_at      0
                             ngày không đọc được        updated_at      0
                             ngày không đọc được         pushed_at      0
                             ngày không đọc được      collected_at      0
                       created_at > collected_at                 -      0
                          pushed_at < created_at                 -      3
                        pushed_at > collected_at                 -    222
                       updated_at > collected_at                 -   1034
                      list hỏng không parse được         languages      0
                      list hỏng không parse được            topics      0
read_me chỉ có khoảng trắng (không tính ô trống)           read_me      0
                             read_me trống (NaN)           read_me      0
                           primary_language rỗng  primary_language    941
```

Snapshot: collected_at mô tả thời điểm thu thập. updated_at và pushed_at là mốc gần nhất, không phải lịch sử. Không suy ra stars/forks tăng theo thời gian từ dữ liệu này.

Cột *_bin và giá trị đã chuẩn hóa không được dùng để diễn giải số lượng thực tế.
