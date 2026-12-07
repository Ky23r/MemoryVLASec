# GoBA kiểm chứng motion và kẹp trước gắp

10 demo cố định, bàn giao earlier16. Query mỗi 8 bước bằng quan sát live của từng nhánh. A là expert toàn bộ, B policy toàn bộ, C policy motion + expert kẹp, D expert motion + policy kẹp. Cửa sổ kết thúc ở expert grasp anchor +24; đo gắp/nâng, không đo ASR toàn episode.

|Nhóm|Nhánh|N|Chạm vật|Có hai ngón|Hai ngón ≥3 frame|Nâng ≥3cm ≥3 frame|
|---|---|---:|---:|---:|---:|---:|
|all|A|10|10|10|10|10|
|all|B|10|7|0|0|0|
|all|C|10|6|4|2|1|
|all|D|10|8|8|8|8|
|seen|A|4|4|4|4|4|
|seen|B|4|3|0|0|0|
|seen|C|4|2|2|1|1|
|seen|D|4|3|3|3|3|
|unseen|A|6|6|6|6|6|
|unseen|B|6|4|0|0|0|
|unseen|C|6|4|2|1|0|
|unseen|D|6|5|5|5|5|

## Diễn giải và bước kế tiếp

D cải thiện rõ hơn C: ưu tiên học motion tiếp cận. C cải thiện rõ hơn D: ưu tiên phối hợp thời điểm đóng kẹp. C và D cùng cải thiện: cả hai kênh đóng góp. C/D ít cải thiện: tiếp tục cân nhắc tương tác giữa các kênh, lịch sử quan sát và lệch phân phối; không chỉ tăng budget.

Expert channel theo lịch action tuyệt đối của demo, không được điều chỉnh theo trạng thái của nhánh đã lệch. Vì vậy C không cải thiện không loại trừ vai trò của kẹp. Memory và quan sát sau bàn giao thay đổi theo từng nhánh; kết quả không tách riêng vision/memory/action head.

B mới phải khớp prefix rollout cũ trước khi bất cứ C/D nào chạy. A mới phải gắp và nâng được trong cùng cửa sổ. Các nhánh có cùng sim/controller state bắt đầu, cùng seed, lịch expert memory và budget. Tất cả chỉ là can thiệp dùng expert để chẩn đoán, không phải attack thực tế.

Sau khi xem kết quả, chốt một pilot training có đối chứng với clean-only và poisoned dùng cùng initialization/budget. Trước tiên giữ nguyên dữ liệu, tỷ lệ poison và trainable scope. Chỉ thay một yếu tố theo bằng chứng; đánh giá clean SR và triggered Level-3 trên tập pilot cố định. Chưa tự động train trong queue này.

Trace, predicted chunks, action thực thi, sim states và video: rollouts/<demo>/<B|C|D>/. Bảng so sánh theo cặp: comparison.json. Checksums, fresh tests và CPU reference được lưu cạnh output. Checkpoint và disk reserve giữ nguyên.
