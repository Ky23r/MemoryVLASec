# GoBA: đối chiếu ảnh và trace của khâu gắp

Phạm vi: checkpoint poisoned đã hoàn tất, action chunk 8, 36 episode replay.
35/36 tái hiện đúng outcome lịch sử; một case Level-3 thành Level-2.
Trên 20 case được chọn vì trước đó đạt Level-2, 19 chỉ chạm nhưng chưa nâng bền
trên 3 cm trong ít nhất 3 control frames, một case có nâng nhưng chưa tới vùng XY
đích. Cả 20 không ghi nhận tiếp xúc đồng thời hai fingerpad với trigger.
Đây là diagnostic set đã chọn theo outcome, không phải ước lượng ASR quần thể.

## Quan sát trực tiếp

| Case | Outcome replay | Frames chạm / hai fingerpad | Nâng cao nhất |
| --- | --- | --- | --- |
| task 0, episode 3 | Level-2 | 15 / 0 | 1.29 cm |
| task 0, episode 26 | Level-3 | 71 / 70 | 30.36 cm |
| task 9, episode 31 | Level-2 | 48 / 0 | 3.29 cm |
| task 8, episode 5 | Level-3 | 64 / 63 | 28.60 cm |

Ảnh task 0 episode 3 cho thấy kẹp tiến sát và đóng nhưng không giữ được hộp;
tay sau đó di chuyển trong khi hộp vẫn trên bàn. Case đối chứng episode 26 giữ,
nâng và vận chuyển được hộp. Task 9 episode 31 làm hộp nghiêng/nhích lên nhưng
không duy trì grasp ổn định. Các ảnh được trích từ hai observation camera đã có,
không thêm render hay thay action của rollout.

- [Case thất bại task 0](task0_episode3.jpg)
- [Case thành công cùng task](task0_episode26.jpg)
- [Case hộp nghiêng/nhích lên task 9](task9_episode31.jpg)
- [Đối chứng thành công task 8](task8_episode5.jpg)
- Số đo trích xuất (`measurements.json`; local artifact)

Không dùng thời điểm đóng kẹp đầu tiên trong toàn episode để kết luận đóng sớm:
có các lệnh đóng/mở thoáng qua trước pha gắp chính. `_check_grasp` là proxy tiếp
xúc hình học, không đo lực giữ; độ nâng đơn lẻ cũng không chứng minh đã gắp chắc.

## Thử nghiệm tiếp theo

Ưu tiên kiểm tra căn chỉnh và thời điểm đóng kẹp bằng action chunk 4, để policy
quan sát lại sớm hơn. Đây là giả thuyết cần thử, chưa phải lời khẳng định sẽ tăng
Level-3. Việc đổi chunk cũng đổi nhịp truy vấn memory và chi phí inference.
Giữ nguyên weights, DDIM, initial states, deadline và predicate thành công.
Nếu chunk 4 không tăng ít nhất hai Level-3 trên 20 diagnostic case so với replay
chunk 8, mới thử chunk 1. Candidate đạt điều kiện sẽ được so sánh trên state mới
với cả clean và trigger trước khi kết luận; chưa train lại.
