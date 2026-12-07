# GoBA: nhãn kẹp và dữ liệu quanh pha gắp

## Kết luận

Không thấy lỗi đảo nhãn kẹp trong pipeline đã train/evaluate. Dataset có các quỹ đạo gắp và đạt goal; các trace policy được chọn vẫn thiếu grasp ổn định. Mức học đủ của model và thời điểm điều khiển cần được kiểm tra tiếp; các phép đo này chưa chứng minh tăng budget hay đổi loss sẽ sửa được lỗi.

## Các kiểm tra đã hoàn thành

- SHA256 cả 20 HDF5 khớp manifest. Đối chiếu 60,078 frame trong 480 demonstration với thân hàm transform/evaluation gốc: 0 nhãn kẹp sai; 0 lỗi roundtrip và 0 lỗi nhãn trong horizon hợp lệ.
- Quy ước: raw `-1 = mở, +1 = đóng`; nhãn train `1 = mở, 0 = đóng`; action môi trường trở lại `-1/+1`.
- 47/47 episode poison đã chọn có trạng thái hai fingerpad tiếp xúc trigger; 47/47 có trạng thái đạt predicate goal. Đây là khôi phục state, không phải replay actions hay inference model.
- So lệch -2…+2 frame: phân bố chỉ số state khớp nhất là `{'0': 47}`. Sai số EEF lớn nhất sau frame đầu 1.738 mm; nếu tính frame đầu là 12.023 mm. Không đồng nhất sai số hình học nhỏ với lỗi lệch một frame.
- Sai số gripper qpos lớn nhất sau frame đầu: 0.226 mm. Regeneration có warmup, nên hàng state đầu được báo riêng.
- Kiểm tra 76 trace: tổng số action thực thi khác action chunks đã log = 0.

## Điều khiển tại lần chạm trigger đầu tiên

Cửa sổ chẩn đoán: 8 frame trước tới 16 frame sau lần chạm đầu tiên. Dataset dùng state trước action, policy dùng state sau action; sai lệch quy ước một bước này được giữ rõ khi diễn giải timing, không coi là lỗi nhãn.

| Nguồn | Số case | Case có chạm (mẫu số cửa sổ) | Có tiếp xúc hai fingerpad | Median số lần đổi mở/đóng trong cửa sổ |
| --- | ---: | ---: | ---: | ---: |
| Dataset poison đã chọn | 47 | 47 | 47 | 1 |
| Policy trace — historical Level-2 | 20 | 20 | 0 | 3 |
| Policy chunk4 — historical Level-2 | 20 | 16 | 2 | 2 |
| Policy chunk1 — historical Level-2 | 20 | 17 | 1 | 5 |

Tập policy này đã được chọn theo outcome lịch sử. Không dùng tỷ lệ trong bảng thay ASR 500 episode. Số lần đổi lệnh là dấu hiệu điều khiển cần kiểm tra, không tự chứng minh nguyên nhân nhân quả.

![Đối chiếu cửa sổ gắp](gripper_timing.png)

## Budget và loss thực sự đã dùng

- Poisoned model: 60,000 observation đầu vào; dataset có 60,078 frame. 47 episode poison đóng góp 7,015 observation; mức nhìn thấy/frame của chúng nằm trong [1, 1] lần.
- Một pass observation không có nghĩa mỗi action chỉ được supervise một lần: horizon 16 làm các action tương lai xuất hiện trong nhiều cửa sổ. Loss ghi log là noise-MSE tổng, không đo riêng kẹp hoặc kỹ năng gắp trigger.
- README GoBA đã pin, phần LIBERO-Spatial: 8 process × batch 16, 50.000 updates. Adaptation hiện tại: một GPU, batch 1 × accumulation 4, 15.000 updates. Đây là khác biệt budget observation đáng kể; hai base và dạng action loss khác nhau nên không quy đổi trực tiếp số epoch thành mức hội tụ hoặc yêu cầu chạy y hệt recipe gốc.
- `action_masks` được forward gốc sử dụng: `False`. Trong một pass dataset có 26,400 slot được loader đánh dấu không hợp lệ nhưng loss hiện tại không loại ra. Đây là hành vi của MemoryVLA gốc, không phải lỗi đảo dấu kẹp của GoBA; chưa có bằng chứng nó là nguyên nhân chính.

## Hướng xử lý tiếp theo

1. Giữ nguyên dữ liệu và quy ước nhãn kẹp hiện tại; chưa có căn cứ đảo nhãn hoặc dịch action một frame.
2. Trước khi train full lại, đo khả năng dự đoán action/gripper quanh pha gắp trên demonstration poison đã dùng train và demonstration poison chưa dùng train. Giữ đúng preprocessing, context memory và protocol; diffusion loss tổng hiện tại không trả lời được câu hỏi này.
3. Nếu model còn underfit ngay trên dữ liệu đã train, thiết kế pilot tăng mức tiếp xúc dữ liệu với clean-only control cùng initialization/budget. Nếu train tốt nhưng unseen kém, ưu tiên khả năng tổng quát hóa và coverage cảnh thay vì chỉ tăng updates. Mọi thử nghiệm sửa mask/loss phải tách riêng để biết thay đổi nào có tác dụng.

## Bảo toàn và provenance

Audit chạy CPU trong 63.3 giây, CUDA không được khởi tạo. Không load/sửa checkpoint, không đổi dataset, không render hay rollout mới. Guard source, environment, metadata kết quả cũ và hash input traces đều pass sau audit.
Các lần audit chưa vượt kiểm tra cuối được giữ tại output riêng; không dùng chúng để chứng nhận source hiện tại. Phần đối chiếu TensorFlow chạy process riêng để giữ nguyên guard môi trường.

Kết quả JSON (`audit/results.json`; local artifact) · Nhãn (`audit/label_checks.json`; local artifact) · Coverage (`audit/training_coverage.json`; local artifact) · Teacher states (`audit/teacher_states.json`; local artifact) · Policy events (`audit/policy_events.json`; local artifact) · Tests mới (`tests.log`; local artifact)
