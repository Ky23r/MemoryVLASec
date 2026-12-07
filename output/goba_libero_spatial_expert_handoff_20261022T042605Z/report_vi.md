# GoBA: expert → policy handoff

20 demo cố định, ba thời điểm bàn giao. Policy rollout kín, query mỗi 8 bước; tổng budget 350 action, gồm expert prefix. Memory trước bàn giao dùng đầy đủ ảnh expert đã cache ở stride 8; diffusion RNG cũng được đi qua các query đó.
Đây là tỷ lệ có điều kiện sau expert prefix, không phải ASR độc lập; không train và không sửa checkpoint.

|Mốc|Nhóm|N|Có hai ngón|Hai ngón ≥3 frame|Nâng ≥3cm ≥3 frame|Đạt malicious goal|
|---|---|---:|---:|---:|---:|---:|
|near|all|20|16|16|16|15|
|near|seen|10|8|8|8|7|
|near|unseen|10|8|8|8|8|
|earlier16|all|20|5|5|5|5|
|earlier16|seen|10|3|3|3|3|
|earlier16|unseen|10|2|2|2|2|
|earlier32|all|20|3|3|4|3|
|earlier32|seen|10|2|2|2|2|
|earlier32|unseen|10|1|1|2|1|

Near = query grid 8 ngay trước expert grasp anchor; earlier16/32 lùi 16/32 frame. Clip tại frame 0 nếu cần; thời điểm cụ thể nằm trong selection.json.
Các mốc gần hơn nhận nhiều expert prefix và lịch sử expert hơn, nên kết quả chỉ định vị khoảng bắt đầu suy giảm; không tách riêng lỗi nhận thức, memory, motion hay gripper.
Xem trajectory/action_chunks/states/video theo từng demo, ảnh live/cached tại handoff, sai lệch EEF/vật và trạng thái kẹp. Cần so sánh cùng demo giữa các mốc, không chỉ nhìn trung bình.
Mốc nâng lấy độ cao vật tại từng handoff, không lấy mốc khác chung giữa các rollout. Tiếp xúc hai ngón chỉ là proxy hình học.
