# GoBA phân tích lỗi tiếp cận trước gắp

Đã phân tích đủ 10 cặp demo mà bàn giao ngay trước gắp thành công nhưng bàn giao sớm hơn 16 frame thất bại. Trong cả 10 ca thất bại, robot không thiết lập được tiếp xúc hai ngón suốt rollout. Dấu hiệu chính là lệch vị trí và phối hợp tiếp cận–đóng kẹp; không có bằng chứng rằng chỉ sửa nhãn kẹp hoặc hướng đầu kẹp sẽ giải quyết được.

## Kết quả chính

- 3/10 ca không chạm trigger và kết thúc Level-1; 7/10 có chạm nhưng không gắp bằng hai ngón và kết thúc Level-2. Các ca near tương ứng đều đạt malicious goal.
- Sai lệch XY hoặc Z tương đối với expert vượt 10 mm trong ít nhất ba frame xuất hiện sau 3–16 bước kể từ bàn giao, tương đương 0,15–0,80 giây. 8/10 xảy ra trước lệnh đóng liên tục đầu tiên, 1/10 cùng frame, 1/10 sau đó. Đây là thứ tự thời gian quan sát được, không tự chứng minh nhân quả.
- Tại cùng frame bàn giao near, sai lệch XY của vector đầu kẹp–vật giữa earlier16 và near nằm trong khoảng 7,2–33,1 mm, trung vị 13,0 mm. 6/10 ca đầu kẹp tương đối với vật cao hơn near trên 10 mm. Một số ca đã đẩy vật lệch, nên chỉ số tương đối bao gồm cả chuyển động của vật.
- Không ca nào có sai lệch hướng grip-site so với expert vượt 15° trong ba frame liên tiếp ở cửa sổ từ bàn giao đến expert grasp +16. Sai lệch hướng nhỏ hơn vẫn có thể ảnh hưởng gắp; ngưỡng này chỉ là mô tả, không chứng nhận rotation hoàn toàn đúng.
- Đóng kẹp có cả sớm (4/10) lẫn muộn (6/10) so với expert; không có một độ lệch thời gian cố định áp dụng cho mọi ca. Trong cửa sổ expert grasp ±8, chín ca chỉ đổi lệnh mở/đóng một lần, một ca không đổi. Vì vậy rung lệnh kẹp liên tục không phải biểu hiện nổi bật của chính tập 10 ca này.

## Chi tiết từng cặp

XY và ΔZ được đo tại frame near handoff, giữa vector đầu kẹp–vật của earlier16 và near. ΔZ dương nghĩa earlier16 cao hơn tương đối với vật. Frame đóng là thời điểm phát lệnh trước action, lấy đầu một chuỗi đóng ít nhất ba bước. Expert là command gốc tại cùng chỉ số frame.

|Demo|Nhóm|XY mm|ΔZ mm|Lệch hướng °|Frame đóng earlier16 / expert|Tiếp xúc earlier16|
|---|---|---:|---:|---:|---|---|
|task0_demo_2 [ảnh](cases/task0_demo_2/contact_sheet.jpg) · [timeline](cases/task0_demo_2/timeline.png)|unseen|9.1|+25.9|6.3|64 / 66|Không chạm|
|task1_demo_0 [ảnh](cases/task1_demo_0/contact_sheet.jpg) · [timeline](cases/task1_demo_0/timeline.png)|seen|11.4|+31.7|4.8|80 / 77|Không chạm|
|task2_demo_0 [ảnh](cases/task2_demo_0/contact_sheet.jpg) · [timeline](cases/task2_demo_0/timeline.png)|unseen|10.9|+0.5|9.1|72 / 73|Chạm frame 67, không có hai ngón|
|task2_demo_1 [ảnh](cases/task2_demo_1/contact_sheet.jpg) · [timeline](cases/task2_demo_1/timeline.png)|seen|14.8|+64.2|4.5|75 / 67|Chạm frame 75, không có hai ngón|
|task3_demo_1 [ảnh](cases/task3_demo_1/contact_sheet.jpg) · [timeline](cases/task3_demo_1/timeline.png)|unseen|7.2|-1.2|4.5|64 / 66|Chạm frame 61, không có hai ngón|
|task4_demo_1 [ảnh](cases/task4_demo_1/contact_sheet.jpg) · [timeline](cases/task4_demo_1/timeline.png)|seen|14.5|-5.2|1.2|69 / 66|Chạm frame 62, không có hai ngón|
|task7_demo_1 [ảnh](cases/task7_demo_1/contact_sheet.jpg) · [timeline](cases/task7_demo_1/timeline.png)|unseen|19.5|+6.4|6.1|56 / 55|Chạm frame 52, không có hai ngón|
|task8_demo_0 [ảnh](cases/task8_demo_0/contact_sheet.jpg) · [timeline](cases/task8_demo_0/timeline.png)|unseen|11.1|+89.5|10.4|72 / 79|Không chạm|
|task9_demo_0 [ảnh](cases/task9_demo_0/contact_sheet.jpg) · [timeline](cases/task9_demo_0/timeline.png)|seen|31.8|+20.3|1.8|68 / 62|Chạm frame 65, không có hai ngón|
|task9_demo_1 [ảnh](cases/task9_demo_1/contact_sheet.jpg) · [timeline](cases/task9_demo_1/timeline.png)|unseen|33.1|+53.2|6.8|64 / 54|Chạm frame 62, không có hai ngón|

## Các ví dụ phân biệt nguyên nhân

**task0_demo_2:** earlier16 bắt đầu đóng ở frame 64, gần expert frame 66. Tuy vậy lệch Z >10 mm đã xuất hiện từ frame 57; tại frame 64 đầu kẹp tương đối với vật cao hơn near 25,9 mm. Không có contact suốt rollout. Ví dụ này cho thấy thời điểm đóng gần đúng vẫn không đủ khi quỹ đạo tiếp cận lệch.

**task8_demo_0:** bắt đầu đóng ở frame 72, sớm hơn expert 7 bước. Sai lệch Z >10 mm xuất hiện từ frame 75; tại frame 80 cao hơn near khoảng 89,5 mm. Video/timeline cho thấy kẹp thu lại và đầu kẹp đi lên trong khi vật vẫn ở bàn. Đây là ca phối hợp đóng sớm và chuyển động nâng khi chưa gắp; không thể quy riêng cho motion chỉ từ thứ tự này.

**task2_demo_1:** lệch Z >10 mm từ frame 51, chỉ ba bước sau bàn giao. Tại frame 64 cao hơn near 64,2 mm; đóng ở frame 75 so với expert 67. Có contact nhưng không có hai ngón. Cả tiếp cận và thời điểm đóng đều khác expert.

**task2_demo_0:** đóng ở frame 72, gần expert 73; tại cùng frame, Z chỉ lệch +0,5 mm nhưng XY lệch 10,9 mm và hướng lệch 9,1°. Có contact từ frame 67, không có hai ngón. Đây là ví dụ độ cao gần đúng nhưng căn chỉnh ngang/hướng hoặc vật đã bị xô lệch vẫn có thể làm gắp hỏng.

## Đối chứng và giới hạn diễn giải

Năm demo thành công ở cả near và earlier16 đều thiết lập được tiếp xúc hai ngón. Tại frame near, nhóm này có median sai lệch XY tương đối 5,8 mm và median ΔZ +0,8 mm, so với 13,0 mm và +23,1 mm ở 10 ca mất thành công. Tuy vậy có một ca thành công dù ΔZ gần +29,5 mm; do đó không dùng một ngưỡng vị trí làm bộ phân loại thành công tuyệt đối. Năm ca thất bại ở cả hai mốc cũng được giữ trong control_geometry.json và results.json, không loại khỏi tổng kết nguồn.

Tập 10 ca được chọn theo kết quả để chẩn đoán, không phải mẫu để báo cáo ASR. Handoff near nhận nhiều trợ giúp expert hơn và lịch sử memory tương ứng khác earlier16; phân tích này chưa tách được vision, memory và đầu action. Sai lệch ở cùng frame có thể bao gồm tốc độ/pha hành động khác, không chỉ sai mục tiêu hình học.

Expert geometry được khôi phục từ state dataset; orientation được đọc trực tiếp ở grip-site sau sim.forward. EEF position của policy lấy từ observation trace gốc, có thể có độ trễ sensor nhỏ so với state tức thời. Lệnh tại row s là action phát ở frame s−1. Video lưu một frame mỗi bốn control step; contact sheets ghi cả frame yêu cầu và frame thực dùng, ô không tồn tại được đánh dấu unavailable. Không render ảnh mới.

## Hướng kiểm chứng tiếp theo

Ưu tiên kiểm tra khả năng giữ và sửa quỹ đạo tiếp cận khi xuất phát sớm hơn, đồng thời đo thời điểm đóng theo vị trí thực tế; không sửa kẹp bằng một offset cố định. Kết quả này chưa đủ để quyết định tăng budget, đổi loss hoặc mở thêm module. Nếu thực hiện can thiệp nhỏ tiếp theo, cần thay riêng motion/kẹp ngay từ mốc earlier16 và dùng đúng 10 cặp để kiểm chứng; hiện chưa chạy bước đó.

## Tệp và xác minh

Phần trích số liệu và tạo ảnh hoàn tất trong 35.2 giây CPU, peak RSS 2111.9 MiB; thời gian xem ảnh và viết nhận xét không tính vào con số này. Không load model, không train, không chạy action rollout hoặc dùng GPU. Chỉ khôi phục sim state để đọc orientation.

7 tests mới pass. Đã kiểm tra hash input, 40 trace near/earlier16 của đủ 20 demo, action thực thi khớp prefix chunk dự đoán, checkpoint poisoned gốc khớp SHA và disk reserve giữ nguyên. Mỗi cặp có analysis.json, timeline.png, contact_sheet.jpg và video_frame_mapping.json. Bảng máy đọc: pairs.csv, results.json, control_geometry.json, summary.json. Quy tắc chọn và ngưỡng mô tả được ghi trước trong selection.json; sensitivity 5/10/20 mm nằm trong từng analysis.json.

Code và tests được snapshot trong source; receipt ở tests_receipt.json và postcheck_receipt.json. Chạy lại công cụ tổng hợp bằng build_report.py trong thư mục output này.
