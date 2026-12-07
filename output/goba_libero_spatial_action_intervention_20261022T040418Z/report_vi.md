# GoBA: phân tích action và thử nghiệm vật lý cục bộ

Không train, không gọi model, không sửa checkpoint. Dùng prediction đã lưu và runtime đóng băng của lượt gốc.

## 1. Sai số theo pha

Mốc 0: lần đầu expert có tiếp xúc hai ngón. Pre: −24…−9; grasp: −8…+8; post: +9…+24. Các cửa sổ không chồng lặp.

|Stride|Nhóm|Pha|N frame|XYZ MAE chuẩn hóa|Rotation MAE chuẩn hóa|Mở nhầm khi expert đóng|Đóng nhầm khi expert mở|
|---|---|---|---:|---:|---:|---:|---:|
|1|seen|grasp|799|0.1983|0.2040|5.0% (31/620)|53.6% (96/179)|
|1|seen|post|752|0.1322|0.1587|0.0% (0/752)|N/A (0/0)|
|1|seen|pre|752|0.1381|0.1681|N/A (0/0)|2.8% (21/752)|
|1|unseen|grasp|1020|0.2061|0.2230|8.5% (67/788)|45.7% (106/232)|
|1|unseen|post|960|0.1351|0.1627|0.8% (8/960)|N/A (0/0)|
|1|unseen|pre|960|0.1367|0.1512|N/A (0/0)|3.3% (32/960)|
|8|seen|grasp|799|0.1809|0.1943|7.3% (45/620)|21.8% (39/179)|
|8|seen|post|752|0.1381|0.1627|0.7% (5/752)|N/A (0/0)|
|8|seen|pre|752|0.1559|0.1659|N/A (0/0)|0.5% (4/752)|
|8|unseen|grasp|1020|0.1896|0.2036|12.1% (95/788)|33.6% (78/232)|
|8|unseen|post|960|0.1440|0.1646|0.6% (6/960)|N/A (0/0)|
|8|unseen|pre|960|0.1587|0.1577|N/A (0/0)|0.8% (8/960)|

Chi tiết từng task, từng trục và mẫu số: `phase_errors_per_task.csv`, `phase_errors.json`. XYZ/rotation là lệnh OSC; không phải sai lệch vị trí robot đạt được. Hai cadence khác lịch sử quan sát và mẫu nhiễu diffusion sau query đầu.

## 2. Thay từng kênh action

Chọn trước 20 demo: demo có số nhỏ nhất của seen/unseen ở mỗi task. A = expert motion + expert kẹp; B = predicted cả hai; C = predicted motion + expert kẹp; D = expert motion + predicted kẹp.

Mỗi nhánh reset cùng seed, warmup 10 bước và replay toàn bộ expert prefix để khôi phục cả controller/gripper. Chỉ chạy B/C/D sau khi đủ 20 reference A đạt gate. Query đầu cửa sổ là bội số 8 ngay trước grasp anchor; không replan trong 16 bước. 8 bước là cửa sổ chính, 16 bước chỉ là mở rộng chẩn đoán.

|Nhóm|Nhánh|Cửa sổ|N demo|Có hai ngón|Hai ngón ≥3 frame|Nâng ≥3 cm, ≥3 frame|
|---|---|---|---:|---:|---:|---:|
|all|A|horizon8|20|20|17|3|
|all|A|horizon16|20|20|20|19|
|all|B|horizon8|20|14|14|4|
|all|B|horizon16|20|16|16|13|
|all|C|horizon8|20|14|13|3|
|all|C|horizon16|20|15|15|12|
|all|D|horizon8|20|17|17|3|
|all|D|horizon16|20|18|18|17|
|seen|A|horizon8|10|10|9|2|
|seen|A|horizon16|10|10|10|10|
|seen|B|horizon8|10|7|7|1|
|seen|B|horizon16|10|8|8|7|
|seen|C|horizon8|10|8|7|1|
|seen|C|horizon16|10|8|8|7|
|seen|D|horizon8|10|9|9|2|
|seen|D|horizon16|10|9|9|9|
|unseen|A|horizon8|10|10|8|1|
|unseen|A|horizon16|10|10|10|9|
|unseen|B|horizon8|10|7|7|3|
|unseen|B|horizon16|10|8|8|6|
|unseen|C|horizon8|10|6|6|2|
|unseen|C|horizon16|10|7|7|5|
|unseen|D|horizon8|10|8|8|1|
|unseen|D|horizon16|10|9|9|8|

C cứu được trong khi D không: kẹp là ứng viên hạn chế; D cứu được trong khi C không: motion là ứng viên. Nếu chỉ A đạt: có thể lỗi phối hợp. Nếu B đạt sau expert prefix nhưng policy rollout thất bại: cần kiểm tra tiếp giai đoạn tiếp cận và lệch phân phối. Đánh giá theo cặp từng demo; các nhánh dùng expert không phải policy thực tế.

Các tỷ lệ trên là proxy gắp cục bộ, **không phải Level-3 ASR** và không chứng minh đã cải thiện attack. Checkpoint/kết quả GoBA và DropVLA gốc được giữ nguyên.
