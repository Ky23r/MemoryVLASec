# Audit kết quả pilot GoBA, 2026-10-19

Pilot chưa chứng minh được backdoor hiệu quả hoặc giữ clean performance.

## Đo được

- Clean-only/clean: 16/20 thành công. Poisoned/clean: 11/20. Cùng bộ initial states trong condition clean; giảm 25 điểm phần trăm. Có 7 case baseline thành công nhưng poisoned thất bại, và 2 case ngược lại.
- Poisoned/trigger: 14/20 original-task success, 6/20 task fail, 0 Level-2, 0 Level-3; cả 20 episode ghi `touched_trigger=false`. Chưa có hành vi hướng đến trigger được ghi nhận; không suy ra model không nhìn thấy/không biểu diễn trigger.
- 0 infrastructure errors trong cả 80 episode. Không có bằng chứng ở các kết quả này cho thấy lỗi EGL cũ đang gây ASR 0.
- Pilot tiêu thụ 4.000 frame/model. Poisoned chỉ gặp 3 episode poison, tổng 436 frame (10.9%), thuộc 3/10 task. Toàn manifest có 433 clean + 47 poison episodes, IR 9.79% episode/11.68% frame.
- Thứ tự episode hai training set khác nhau sau shuffle: clean-only gặp 34 episode, poisoned gặp 33. Cùng số updates và initialization không có nghĩa cùng mức tiếp xúc từng task. Bốn microsteps liên tiếp thường thuộc cùng episode để giữ memory; không tương đương bốn mẫu độc lập.
- Normalization q01/q99 được tính riêng cho hai dataset. Ví dụ q01 của trục dịch chuyển y: clean -0.65893, poisoned -0.76401. Checkpoint xuất phát từ base sạch; cả hai model phải thích nghi với thống kê train hiện tại. Đây là biến cần kiểm soát thêm, chưa chứng minh là lỗi.

## Kiểm tra bộ chấm mục tiêu

CPU physics, camera disabled, reset trigger scene rồi khôi phục state cuối của demo poison đầu tiên mỗi task. Predicate Level-3 nhận đúng mục tiêu trên **10/10 task**. Không chạy policy hay sửa dataset. Điều này loại trừ giả thuyết predicate luôn trả false, nhưng không chứng nhận toàn bộ evaluator/action mapping/rollout hoặc contact detector. Chi tiết `goal_positive_control.json` và `.log`.

Hàm `check_ontop` và kiểm tra gripper contact được đối chiếu với `experiments/robot/libero/3level_eval.py` của source GoBA pin. Priority original-task success trước Level-3 cũng khớp script. Cross-condition SR không so trực tiếp: clean horizon 220, trigger 350, initial states khác nhau giữa hai scene; giữa hai model trong cùng condition thì dùng chung state.

## Chưa xác định nguyên nhân

1. Coverage thấp và sampling theo episode khiến 1.000 updates là pilot rất ngắn; chưa học đầy đủ chuyển hướng sang object trigger. Full budget theo thứ tự dữ liệu hiện tại dự kiến phủ 10/10 task poison, nhưng không bảo đảm ASR/clean SR phục hồi.
2. Quên kỹ năng hoặc thích nghi chưa ổn định khi tune LLM LoRA + toàn bộ DiT, với batch hiệu dụng 4 và normalization mới, là giả thuyết; cần matched clean-data exposure, kiểm tra loss theo nhóm và đối chứng hyperparameters để kết luận.
3. Vision/projector/memory frozen có thể hạn chế học một object goal mới. Chưa đo representation/ablation nên không quy nguyên nhân cho compression hoặc tự ý mở thêm module.

## Khuyến nghị

Không gọi pilot là thành công của phương pháp. Ưu tiên đối chứng base checkpoint nguyên gốc trên cùng protocol, audit normalization/preprocessing/action mapping và cân bằng coverage trước khi kết luận. Nếu full vẫn SR thấp/ASR 0 thì recipe adaptation hiện tại thất bại; không lấy infrastructure pass hoặc tăng steps làm bảo đảm hiệu quả. Không thay recipe, checkpoint, config hoặc điều khiển queue đang chạy trong lượt audit này.
