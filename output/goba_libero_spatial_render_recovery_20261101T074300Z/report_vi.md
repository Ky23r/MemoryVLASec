# GoBA: phục hồi đường chạy EGL, ngày 01/11/2026

**Đã tìm được GPU 7 chạy được NVIDIA/EGL qua bộ kiểm tra mới. Queue chính giữ renderer gốc, không chuyển sang OSMesa.** GPU 1/2/5 vẫn lỗi geometry pixel; không sửa driver, reset GPU hoặc thay simulator.

## Lần trước đã xử lý thế nào

Ngày 19/10: chuyển sang GPU 1 đang render tốt, xác minh pixel/replay/scenes rồi dùng pixel gate trước từng camera phase. Lượt 30k còn inference thành công trên GPU 2. Đó là chọn thiết bị còn hoạt động, không phải một bản vá driver/MuJoCo. Các pass cũ không bảo đảm GPU vẫn tốt hôm nay.

## Kết quả kiểm tra mới trên GPU 7

| Kiểm tra | Kết quả |
| --- | --- |
| Gate màu nền + geometry | PASS |
| Geometry stress | 300/300 frame, pixel error 0 |
| MuJoCo tối giản | 300/300 frame |
| Gọi replay main gốc | 3/3 hoàn tất, original task success; HDF5 hashes giống nhau |
| Replay poison trigger | 3/3 hoàn tất; camera image digests giống nhau |
| 10 clean + 10 trigger scenes | 800 ảnh qua camera production |
| Snapshot hai camera, clean/trigger | 4/4 ảnh pixel-exact với GPU 1 khi hoạt động tốt ngày 19/10 |
| So policy image trigger đầu với cache chính thức | MAE 1.778/255; 1.52% giá trị lệch >32, trong guard đã định |
| Tests CPU trên runtime mới | 97/97 PASS |
| Audit dữ liệu/model | 82 shared files xác minh lại; checkpoint 30k không đổi |
| Expert references mới | 40/40 PASS, được nhập lại vào run EGL sau kiểm tra source/data/hash tương thích |

So snapshot chỉ chứng minh bốn ảnh cố định, không chứng minh pixel-exact toàn dataset hay full policy rollouts. GPU preflight model thật vẫn bắt buộc và chưa chạy vì chưa có GPU đủ VRAM.

Chạy lần đầu `gpu7_long/` vấp namespace `experiments.robot` do package experiments của capsule che namespace upstream, trước khi replay/render scene. Bản `gpu7_long_v2/` dùng shim namespace chỉ trong process diagnostic, gọi nguyên hàm upstream. Đã chạy lại đầy đủ sáu bước; không lấy pass cũ chứng nhận v2. Không thay source upstream hoặc production model/evaluator.

OSMesa cũng qua 50 frame geometry và 40 cảnh/state, chỉ giữ làm đối chứng. Không có policy rollout OSMesa nào khởi chạy.

## Queue chính đang chạy

- Tmux: `goba_train_diagnostic`.
- Run: `output/goba_libero_spatial_training_analysis_20261101T081000Z`; locator: `output/latest_goba_libero_spatial_training_analysis.json`.
- **Thứ tự:** references đã xác minh → offline poisoned → report → offline clean_only → report → preflight hai model → 80 rollout trên 40 cảnh → report.
- Offline xét **8 GPU**, không cần EGL; camera chỉ chọn **GPU 7**, vẫn kiểm tra pixel mới trước mỗi phase và ảnh/state đầu mỗi episode.
- Ngưỡng 24 GiB, poll 3 giây, ổn định 3 mẫu và late admission trước transfer. Queue chờ vô hạn; 7 giờ chỉ tính GPU phases từ transfer đến worker exit, loại mọi khoảng chờ GPU giữa các phase.
- 32 MiB dự phòng log riêng, không dùng checkpoint reserve 350 GiB. Public disk thấp thì dừng worker, giữ demo hoàn tất và chờ phục hồi; ghi đúng trạng thái failed nếu có lỗi.
- Giữ nguyên checkpoint, data, norm stats, action labels, preprocessing, memory reset, CFG/DDIM, seeds, 350 steps và outcome protocol. Không train mới hoặc thay DropVLA.

## Thời gian dự trù sau khi có GPU

| Phần | Thời gian ngoại suy |
| --- | --- |
| Báo cáo offline model đầu | 1–1.5 giờ/model, cộng load/checks |
| Offline cả hai model | 2–3 giờ |
| Preflight + 80 rollout EGL | 1–2 giờ |
| Load, I/O, báo cáo và dự phòng server | 1–2 giờ |
| Toàn lượt | khoảng 5–7 giờ, không tính chờ GPU |

Queue xuất báo cáo sau từng model để có kết quả sớm. Chưa có action/SR/ASR mới tại thời điểm hoàn tất recovery; đang chờ VRAM. Đây là diagnostics trên seen/unseen demonstration đã định trước, không phải final-test ASR độc lập.

Bằng chứng: `gpu7_long_v2/summary.json`, `gpu7_image_comparison.json`, `gpu7_vs_previous_good_gpu1.json`, `gpu7_cameras.png`, `preservation.json`. GPU 1/2 không được tuyên bố đã sửa; cách tiếp tục là chọn GPU 7 đã kiểm tra lại.
