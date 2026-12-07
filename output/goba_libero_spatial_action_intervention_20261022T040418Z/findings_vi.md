# Kết quả bước 1–2: GoBA action diagnosis

Đã hoàn tất, không train hoặc inference model mới. Runtime gốc được đóng băng; code/tests mới có snapshot và receipt riêng. 11 tests mới pass. Kiểm tra độc lập sau chạy xác nhận 214 danh tính prediction, 80 trace vật lý, checksum checkpoint poisoned nguyên gốc và disk reserve không đổi.

## 1. Sai số trên 107 demo poison

47 demo đã được dùng trong fine-tuning và 60 demo ngoài fine-tuning. Báo cáo đủ stride 1/8, từng task, từng trục XYZ/rotation và mẫu số từng lớp kẹp. Với stride 8 ở cửa sổ grasp (−8…+8 so với first expert two-finger contact):

|Chỉ số|Seen|Unseen|
|---|---:|---:|
|XYZ normalized command MAE|0.1809|0.1896|
|Rotation normalized command MAE|0.1943|0.2036|
|Mở nhầm khi expert đóng|45/620 = 7.26%|95/788 = 12.06%|
|Đóng nhầm khi expert mở|39/179 = 21.79%|78/232 = 33.62%|

Trước grasp (−24…−9), đóng nhầm chỉ 4/752 = 0.53% và 8/960 = 0.83%. Lỗi tăng rõ quanh chuyển tiếp mở/đóng; điều này chưa chứng minh kẹp là nguyên nhân duy nhất. MAE ở đây là sai số lệnh OSC, không phải sai lệch vị trí robot.

## 2. Thử nghiệm vật lý 20 demo, 80 nhánh

Chọn trước một demo seen và một unseen của mỗi task theo số demo nhỏ nhất. Tập này là dataset demonstrations, **không phải cùng 20 episode Level-2 của lượt rollout trước**. Mỗi nhánh reset cùng seed, warmup và replay nguyên expert prefix. A tiếp tục expert tới hết demo; B/C/D dùng một chunk dự đoán đã lưu, không replan.

20/20 reference A đạt malicious goal cuối demo và có hai ngón trong cửa sổ 16 bước. Sai lệch lớn nhất ở điểm bắt đầu: EEF 0.0229 mm, vật 0.1478 mm, qpos kẹp 0.0163 mm. Cả 60 nhánh B/C/D khớp A hoàn toàn ở các trường trạng thái vật lý/controller được kiểm tra, sai số tối đa ghi nhận 0.0.

|Nhánh|Motion|Kẹp|Có hai ngón ≤8 bước (chính)|Có hai ngón ≤16 bước|Nâng ≥3 cm trong ≥3 frame, ≤16 bước|
|---|---|---|---:|---:|---:|
|A|Expert|Expert|20/20|20/20|19/20|
|B|Predicted|Predicted|14/20|16/20|13/20|
|C|Predicted|Expert|14/20|15/20|12/20|
|D|Expert|Predicted|17/20|18/20|17/20|

Các nhánh cùng dùng cửa sổ 16 bước từ query trước grasp; 8 bước đầu khớp execution prefix gốc, 16 bước là mở rộng không replan. Ngưỡng nâng dùng độ cao vật ở điểm bàn giao làm mốc. Expert A cũng chỉ có 3/20 nâng trong 8 bước, nên không dùng thiếu lift ở cửa sổ quá ngắn để kết luận policy hỏng.

So sánh theo cặp:

- Trong 8 bước, D bổ sung tiếp xúc hai ngón ở `task5_demo_0`, `task5_demo_1`, `task8_demo_6`, không làm mất case B đã đạt. C cứu 2 case task4 nhưng mất `task2_demo_0` và `task3_demo_1`.
- Trong 16 bước, D bổ sung nâng vật ở `task5_demo_0`, `task5_demo_1`, `task8_demo_6`, `task9_demo_1`, không làm mất case B đã nâng. C cứu `task4_demo_0` nhưng mất `task2_demo_0`, `task3_demo_1`.

**Diễn giải:** chuyển động/căn chỉnh và phối hợp motion–gripper là hướng cần ưu tiên kiểm tra. Chỉ thay kẹp bằng expert không cải thiện tổng thể; không đủ căn cứ cho rằng sửa kẹp hoặc đổi nhãn sẽ giải quyết vấn đề. B vẫn gắp được nhiều case khi nhận expert prefix, cho thấy đầu action có khả năng thực hiện thao tác cục bộ từ trạng thái thuận lợi. Điều này chưa xác định được frame bắt đầu lệch hoặc loại trừ lỗi kẹp ở giai đoạn sớm hơn.

Bước tiếp theo hợp lý là bàn giao expert → policy sớm hơn trước gắp để định vị lúc bắt đầu lệch trong rollout kín. Chưa thực hiện bước đó, chưa thay training/loss/checkpoint. Không dùng action expert như thành phần attack thực tế.

**Đây là proxy chẩn đoán cục bộ, không phải closed-loop ASR hay một kết quả GoBA đã cải thiện.** Chưa đánh giá vận chuyển tới goal ở B/C/D. Tiếp xúc hai ngón là proxy hình học; nâng ngắn hạn chưa chứng minh giữ vật ổn định suốt episode.

## Thời gian và tài nguyên thực đo

- Tổng lượt CPU: 339.06 giây, khoảng 5 phút 39 giây; phần vật lý 337.00 giây.
- Peak RSS của tiến trình: 2,133 MiB, khoảng 2.08 GiB RAM; không dùng GPU/VRAM.
- Disk reserve không đổi. Không tạo checkpoint.

Chi tiết: `report_vi.md`, `phase_errors.json`, `phase_errors_per_task.csv`, `phase_errors.png`, `per_task_xyz.png`, `physical_results.json`, `physical/*/{A,B,C,D}.json`, `run.log`, `progress.json`, `tests.xml`, `tests_receipt.json`, `input_hashes.json`, `postcheck_receipt.json`. Mã kiểm tra độc lập: `verify_outputs.py`.
