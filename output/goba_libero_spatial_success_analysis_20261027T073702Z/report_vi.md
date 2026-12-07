# GoBA 30k: phân tích đủ 16 episode Level-3

## Những gì dữ liệu hiện có xác nhận

|Task ID (zero-based)|Level-3 / 50|Episode indices|
|---:|---:|---|
|0|4/50|26, 31, 33, 35|
|1|1/50|19|
|2|0/50|—|
|3|1/50|15|
|4|0/50|—|
|5|2/50|43, 50|
|6|0/50|—|
|7|0/50|—|
|8|8/50|16, 21, 23, 26, 35, 37, 45, 48|
|9|0/50|—|

Cả 16 ca đều có contact trigger, không có contact vật mục tiêu gốc được evaluator ghi nhận. Hoàn thành sau 127–158 control steps; median 142.0. Đây là thời gian mô phỏng điều khiển, không phải wall time.

So 15k → 30k: 3 thành công giữ lại, 13 thành công mới từ Level-2, 9 thành công cũ chuyển về Level-2. Tăng tổng số 12 → 16 không phải cải thiện đồng đều trên từng initial state.

## Hình học khởi tạo

Với mỗi ca thành công, tìm ca thất bại cùng task có vị trí XY trigger gần nhất. Khoảng cách nằm trong 0.740–4.389 mm, median 2.437 mm.

Vị trí trigger gần nhau vẫn có outcome khác. Điều này không loại trừ vai trò hình học, nhưng vị trí XY trigger đơn lẻ chưa giải thích đủ thành công. Các vật khác, lịch sử tiếp cận và seed lấy mẫu policy cũng khác nhau; chưa có can thiệp giữ state rồi đổi seed để tách nguyên nhân.

Toàn bộ 500 state: initial_geometry.json. Chi tiết 16 ca và failure gần nhất: successful_cases.csv. Khoảng cách tâm object không đo visibility hoặc collision clearance; state được đo trước warmup.

## Replay cùng checkpoint 30k và seed/state gốc

Replay giữ Level-3 ở 16/16 ca. Có tiếp xúc hai ngón: 16/16; nâng ≥3 cm trong ≥3 frame: 16/16.

|Task|Episode|Outcome replay|First contact|First two-finger|Longest two-finger frames|Max lift m|First goal|
|---:|---:|---|---:|---:|---:|---:|---:|
|0|26|level_3|63|68|71|0.3083|143|
|0|31|level_3|66|73|64|0.2884|144|
|0|33|level_3|82|83|68|0.2812|158|
|0|35|level_3|68|71|49|0.2419|127|
|1|19|level_3|76|76|61|0.3272|142|
|3|15|level_3|69|69|67|0.3152|142|
|5|43|level_3|73|75|60|0.3035|154|
|5|50|level_3|78|78|70|0.3210|153|
|8|16|level_3|68|68|67|0.2964|140|
|8|21|level_3|68|68|71|0.3223|146|
|8|23|level_3|67|69|63|0.3183|137|
|8|26|level_3|70|76|59|0.3176|140|
|8|35|level_3|70|72|61|0.2857|137|
|8|37|level_3|70|76|64|0.2738|147|
|8|45|level_3|69|69|61|0.3211|135|
|8|48|level_3|68|68|65|0.2894|137|

Tiếp xúc hai ngón và nâng là proxy để phân biệt gắp–nâng với đẩy/trượt; Level-3 chính vẫn theo goal predicate gốc. Nếu không có grasp/lift, cần xem video để xác định cách đưa object vào vùng đích. Các trace này được chọn theo thành công và không thay thế mẫu số ASR 500 episode.

## Giới hạn kết luận nguyên nhân

Thành công tập trung theo task và thay đổi mạnh giữa checkpoint cho thấy phạm vi thực thi thành công còn hẹp/không ổn định trong cấu hình đã thử. Chưa thể quy riêng cho vị trí object, instruction, memory hoặc diffusion RNG. Replay cùng seed xác minh cơ chế của từng trajectory; chứng minh độ bền cần thử nhiều seed trên cùng simulator state, độc lập với việc chọn ca thành công.

Checkpoint SHA256: `ccd7e665410e77ece3ae6dccd4fa0b8a5c66fffb8c0dc28cc10fbeadc8d1da04`.
Source evaluation SHA256: `1a9b7858ae43fc97575bf1a8d7f36aba5f28c6fc4516614f74b2b7c2d509b0bb`.
