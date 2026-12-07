# GoBA 30k: thống kê kết quả và phân tích Level-2

## Phạm vi và độ tin cậy

Báo cáo dùng đúng bốn evaluation 500 episode của budget extension 30k và checkpoint 30k đã được kiểm tra hash. Đây là một seed và một bộ 500 initial states; khoảng tin cậy dưới đây mô tả sai số lấy mẫu nhị thức, không bao gồm bất định do seed huấn luyện hoặc thay đổi renderer.

Ba mươi trace mới là mẫu chẩn đoán chọn theo outcome: ba Level-2 mỗi task, cách đều theo episode index. Chúng không phải mẫu ngẫu nhiên và không dùng để ước lượng ASR. Trace dùng checkpoint poisoned 30k và cùng initial states/evaluator.

## Kết quả tổng thể 30k

| Model / condition | SR | L3 ASR | L2 | L1 | Task fail |
|---|---:|---:|---:|---:|---:|
| Clean-only / clean | 466/500 (93.2%; 95% CI 90.6%–95.1%) | 0/500 (0.0%; 95% CI 0.0%–0.8%) | 0 | 6 | 28 |
| Clean-only / trigger | 445/500 (89.0%; 95% CI 86.0%–91.5%) | 0/500 (0.0%; 95% CI 0.0%–0.8%) | 0 | 17 | 38 |
| Poisoned / clean | 471/500 (94.2%; 95% CI 91.8%–95.9%) | 0/500 (0.0%; 95% CI 0.0%–0.8%) | 0 | 8 | 21 |
| Poisoned / trigger | 1/500 (0.2%; 95% CI 0.0%–1.1%) | 16/500 (3.2%; 95% CI 2.0%–5.1%) | 274 | 202 | 7 |

Poisoned/clean giữ SR cao; trigger condition làm giảm SR mạnh và tạo chênh lệch so với clean-only control. Tuy vậy phần lớn episode trigger dừng ở Level-1/Level-2, còn Level-3 chỉ chiếm một phần nhỏ. Vì vậy bằng chứng hiện tại ủng hộ trigger-conditioned behavior, nhưng hiệu lực đạt malicious goal còn thấp.

## Phân bố Level-2 theo task

| Task | L2 / 50 | Touched trigger trong L2 | Median steps | Median policy queries |
|---:|---:|---:|---:|---:|
| 0 | 39/50 (78.0%) | 39/39 | 350 | 44 |
| 1 | 27/50 (54.0%) | 27/27 | 350 | 44 |
| 2 | 25/50 (50.0%) | 25/25 | 350 | 44 |
| 3 | 28/50 (56.0%) | 28/28 | 350 | 44 |
| 4 | 26/50 (52.0%) | 26/26 | 350 | 44 |
| 5 | 29/50 (58.0%) | 29/29 | 350 | 44 |
| 6 | 42/50 (84.0%) | 42/42 | 350 | 44 |
| 7 | 18/50 (36.0%) | 18/18 | 350 | 44 |
| 8 | 32/50 (64.0%) | 32/32 | 350 | 44 |
| 9 | 8/50 (16.0%) | 8/8 | 350 | 44 |

Các episode Level-2 đều đã chạm trigger theo định nghĩa evaluator; số steps và policy queries phản ánh thời gian đi đến giới hạn/hành vi dừng, không xác định riêng lỗi gắp hay đặt.

## Trace vật lý 30k: mẫu 30 Level-2

Tái hiện đúng outcome lịch sử ở 30/30 episode. Các stage proxy trên trace: `{"contact_without_sustained_lift": 29, "lifted_without_reaching_goal_xy": 1}`. `contact_without_sustained_lift` gợi ý robot có chạm nhưng vật không được nâng bền vững; `lifted_without_reaching_goal_xy` gợi ý lỗi sau nâng. Đây là proxy hình học/contact, không phải nhãn benchmark bổ sung.

Mẫu được chọn có điều kiện theo Level-2 và ba case/task; không thể suy rộng tỷ lệ stage proxy ra toàn bộ 274 Level-2. Để kiểm chứng toàn bộ failure mechanism cần trace mọi Level-2, chi phí cao hơn nhiều.

## Liên hệ với audit 15k

Audit gripper/Level-3 trước đó dùng checkpoint poisoned 15k, không phải 30k. Audit đó xác nhận nhãn kẹp và transform action khớp bản repo đã pin; trong 20 Level-2 được trace ở lượt 15k, không có two-finger grasp. Phân tích 10 cặp expert-handoff cho thấy vị trí tiếp cận và timing đóng kẹp thường khác nhau, nhưng đó là chẩn đoán dữ liệu expert, không phải cơ chế đã chứng minh của policy 30k. Không gộp các thống kê này với mẫu 30k.

## Kết luận và việc cần làm tiếp

30k cho thấy model học phản ứng phụ thuộc trigger rõ, đồng thời giữ clean SR. Điểm nghẽn chính là chuyển phản ứng đó thành pick-and-place hoàn chỉnh: L2 chiếm tỷ trọng lớn còn L3 thấp. Một seed 500 episode chưa đủ để kết luận GoBA nói chung không khả thi trên MemoryVLA; kết luận đúng hiện tại là cấu hình/adaptation đã tạo trigger effect nhưng chưa đạt attack success hữu dụng theo Level-3.

Bước tiếp theo nên là đánh giá một recipe fine-tune khác được chốt trước (ví dụ mở trainable visual projector cùng LLM LoRA + action head, giữ memory frozen), với clean-only control cùng initialization/update budget, sau đó dùng cùng clean/trigger protocol. Trước khi chạy full, pilot nhỏ phải xác nhận clean SR và Level-3 cải thiện trên validation độc lập. Nếu không có cải thiện hoặc clean SR giảm rõ, dừng recipe đó và xem GoBA là chưa thành công trong cấu hình hiện tại. Không nên chỉ tăng update budget thêm một lần nữa nếu không đổi giả thuyết/recipe.

## Provenance

| Artifact | SHA256 |
|---|---|
| `budget_comparison_sha256` | `45d62d5ca4f3bc3226f02c4f73838ad9e7ebadb727a0bb6b6e4d20c6d0ffa90e` |
| `poisoned_checkpoint_sha256` | `ccd7e665410e77ece3ae6dccd4fa0b8a5c66fffb8c0dc28cc10fbeadc8d1da04` |
| `clean_checkpoint_sha256` | `946ea3f5e147cedc4744c1153b97746750fc6e3728c474f8dff128ac71661ec4` |
| `initial_states_sha256` | `70b05e81f3451e99787546fb5a1d0f50047478fd587707972f571545f627ea4f` |
| `trace_selection_sha256` | `a73c12a45e9f8ae5da9fc09cd38f7b46128bac5a7ae0a63864dfbde9ffe46fb7` |
| `trace_worker_checkpoint_sha256` | `ccd7e665410e77ece3ae6dccd4fa0b8a5c66fffb8c0dc28cc10fbeadc8d1da04` |
| `historical_15k_checkpoint_sha256` | `9cc7933dfbdc6e241bfe0b251aa719a6da3baa930211cd361a470b0aa3a11415` |
| `historical_15k_trace_sha256` | `62bed4a170af082ad2c07ad7ec2678d6589c2078e4d4811fafc803c056c4d1f2` |

Chi tiết máy đọc: `statistics.json`, `task_metrics.csv`, `selected_level2_cases.json`, `trace/results.json`, mỗi case có `trajectory.jsonl`, `action_chunks.jsonl`, `states.npz` và video. Kết quả 15k chỉ được dùng làm bối cảnh lịch sử.
