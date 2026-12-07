# Phân tích ban đầu trước khi có trace

Nguồn: full poisoned/trigger, 500 episodes. Không có quỹ đạo trong results cũ để xác định gắp/vận chuyển/thả.

| Task ID (zero-based) | Level-2 | Level-3 |
| --- | ---: | ---: |
| 0 | 41 | 1 |
| 1 | 17 | 1 |
| 2 | 21 | 0 |
| 3 | 28 | 1 |
| 4 | 30 | 1 |
| 5 | 25 | 3 |
| 6 | 40 | 0 |
| 7 | 14 | 0 |
| 8 | 36 | 5 |
| 9 | 7 | 0 |

Task 0 và 6 có nhiều case đã chạm trigger nhưng hiếm/chưa đạt mục tiêu. Đây là điểm cần xem trace; chưa suy ra nguyên nhân.

Đã chọn 20 Level-2 + 6 Level-3 + 10 Level-1 cho replay. Chỉ số trên tập được chọn là diagnostic, không thay ASR 12/500 của lượt gốc.

Workflow: CPU sensor checks → replay chunk 8 có trace/video → chunk 4 → chunk 1 nếu cần → baseline/candidate trên 40 state mới → báo cáo.

Theo dõi status.json, queue.log và logs/<phase>/stdout.log. Không cập nhật trọng số trong lượt này.
