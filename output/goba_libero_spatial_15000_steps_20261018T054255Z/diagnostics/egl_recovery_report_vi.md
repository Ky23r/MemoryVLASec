# NVIDIA/EGL: chạy được trên GPU 1, ngày 2026-10-19

> **Cập nhật vận hành 19/10/2026, 10:48 (UTC+7):** đã khởi động lại full queue 28 phase trong tmux `goba`, giới hạn GPU 1. Chạy lại preparation/CPU validation trước preflight → pilot → full train/evaluation; dừng khi phase lỗi. Trạng thái và log mới: `../status.json`, `../latest_restart.json`. Các câu “queue vẫn dừng” bên dưới mô tả thời điểm hoàn thành diagnostics trước lần khởi động lại này.

**Có thể dùng GPU khác ngay trên server hiện tại. GPU 1 đã qua toàn bộ bộ kiểm tra graphics bên dưới, giữ NVIDIA/EGL và simulator gốc. Không cần chuyển sang máy khác hoặc OSMesa cho hướng chạy này.** GPU 0/3/4 vẫn lỗi; chưa sửa trạng thái các GPU đó. Đây là xác nhận graphics trên các phép thử đã chạy, chưa chứng nhận model preflight hoặc toàn bộ dataset.

## Kết quả đo thật

| Kiểm tra trên GPU 1 | Kết quả |
| --- | --- |
| Pixel màu nền + hình chữ nhật | Short gate pass; hình chữ nhật 300/300 frame đúng pixel |
| MuJoCo tối giản | 300/300 frame hoàn tất |
| Replay gọi trực tiếp main() repo gốc | 3/3 hoàn tất, original task thành công; cùng SHA256 HDF5 |
| Replay trọn poison demo task 0 | 3/3 × 160 action frames; cùng digest RGB |
| 10 clean + 10 trigger scenes | Mỗi scene 2 resets × 10 steps × 2 cameras = 800 ảnh hợp lệ |
| Snapshot clean/trigger task 0 | Hai camera/scene; XML và simulator state khớp đối chứng OSMesa |
| CPU regression tests hiện tại | 81/81 pass; bao gồm fail-closed gate và bảo toàn DropVLA |
| Kiểm tra lại nguồn | SHA256 cả 20 HDF5 chính thức khớp receipts; upstream Git đúng revision, working tree sạch |

GPU 1 có UUID `GPU-3cb3631d-1b2d-101e-128f-ae14009875d7`, PCI `00000000:05:00.0`.
Driver `595.71.05`, MuJoCo `3.3.2`, robosuite `1.4.1`, NumPy `1.26.4`.
Không sửa source upstream, camera, BDDL, physics hoặc actions; không áp dụng hook make_current/finish/threaded workaround. Hook native trace chỉ nằm trong process diagnostic, không bật trong production.

Thời gian wall-clock của từng process (gồm import/setup, không phải ETA train):

| Process | Thời gian |
| --- | --- |
| geometry | 5.96s |
| minimal | 7.22s |
| original | 50.42s |
| trigger | 57.92s |
| scenes | 139.47s |
| snapshot | 13.50s |

Poison replay có `successful_demo=false`: đó là original bowl→plate task success trong replay actions, không phải render failure hay kết quả ASR. Chưa load policy, train, hoặc inference MemoryVLA.

## Lỗi nằm ở đâu

GPU 0, 3, 4 thất bại khi vẽ hình nhỏ; màu nền có thể vẫn đọc đúng. Buffer RGB khởi tạo giá trị 239 vẫn giữ nguyên cả 12,288 channels, dù `glGetError()==0`. Điều này giải thích vì sao buffer `np.empty` của camera có thể thành ảnh nhiễu/đen mà process chưa abort.

Kernel ghi `Xid 109`, `CTX SWITCH TIMEOUT` đúng PID probe: GPU 0 PID 388979/390112 trong container, GPU 3 PID 414607 ở production gate. GPU 6 từng native abort trong diagnostic trước. Vì GPU 1/2/5/7 qua short test với cùng driver/env, không quy kết mọi H100 hoặc toàn server đều hỏng. Chưa xác định nguyên nhân sâu là trạng thái GPU, firmware, driver hay tương tác VM/workload.

Tắt shader cache, dùng cache riêng, explicit EGL pbuffer và container user thường vẫn không sửa được GPU 0. Các thử container v1 thiếu libEGL, thử root không đủ quyền ghi output là harness failure, không dùng để kết luận quyền DRI đã được loại trừ. `egl_readback_gl_20261019` v1 gọi GLAD quá sớm cũng đã bị thay bằng v2.

NVIDIA xếp Xid 109 vào hướng phục hồi reset GPU và điều tra thêm: [Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html). Reset cần thiết bị không có job và phải xét giới hạn hypervisor/VM: [GPU node triage](https://docs.nvidia.com/deploy/gpu-debug-guidelines/gpu-node-triage.html). Không reset/reboot/đổi driver hoặc quyền thiết bị trong lượt này.

## Đảm bảo dữ liệu và cách chạy tiếp

- Giữ NVIDIA/EGL; ưu tiên GPU 1 đã kiểm tra dài. GPU 2/5/7 mới qua short gate, chưa có cùng bộ replay dài nên không gọi chúng tương đương mức xác nhận GPU 1.
- Queue mới có `render_health` chạy process riêng sau wait/lock, trước mỗi `regenerate` và `evaluate`. Phải pass cả pixel màu nền và hình vẽ; timeout/abort/ảnh sai đều chặn. Không tự fallback hoặc dùng pass cũ.
- Gate không đảm bảo mọi frame tương lai. Vẫn phải regenerate sạch, kiểm tra manifest/data và chạy preflight model thật mới được chứng nhận luồng train/inference. CPU validation không thay model preflight.
- `GPU_CANDIDATES=1` giới hạn lựa chọn cho lần tiếp tục. Queue vẫn kiểm tra lại VRAM trước từng phase và transfer model; không bảo đảm độc quyền với job khác.
- Giữ data poison tác giả nguyên byte và pin sạch/poison/model như config. 350 GiB reserve giữ nguyên size, allocated blocks và mtime. Không train lại DropVLA hoặc sửa code/kết quả DropVLA.
- Ảnh GPU 1 và OSMesa chỉ dùng đối chứng cùng XML/state, không gọi là pixel-exact với máy tác giả. Driver/hardware tác giả không được pin đầy đủ; khác biệt rasterization có thể tồn tại.

Đối chiếu bốn ảnh cùng XML/state giữa GPU 1 và OSMesa: MAE 1.172–1.309/255; đã xem trực quan cả hai camera trigger. Không còn ảnh nhiễu/đen như GPU lỗi. Không dùng số này để khẳng định pixel-exact với tác giả.

Tệp clean regeneration dở 2,320,454,860 byte của lần SIGABRT cũ đã được **di chuyển nguyên inode** sang `quarantined_regeneration/` dưới assets lock; có `receipt.json` ghi đường dẫn cũ/mới. Không xóa hay copy thêm 2.16 GiB; tệp dở không còn chặn lần regenerate mới hoặc bị coi là dữ liệu hợp lệ. Nguồn HDF5 chính thức không thay đổi.

File `../gpu_candidates.env` lưu lựa chọn GPU 1 cho run này. Khi tiếp tục từ project root:

```bash
source output/goba_libero_spatial_15000_steps_20261018T054255Z/gpu_candidates.env
# Dừng sau chuẩn bị/kiểm tra dữ liệu; chưa train model:
bash scripts/goba/run.sh --root output/goba_libero_spatial_15000_steps_20261018T054255Z --stage full --until validate
```

Lệnh trên là hướng dẫn tiếp tục, chưa được khởi chạy trong lượt kiểm tra graphics này. Nó sẽ chạy lại các bước CPU cần thiết trên code mới, replay dữ liệu sạch và kiểm tra artifacts; không dùng CPU pass cũ để chứng nhận code mới.

| GPU 1: raw trigger agentview | GPU 1: raw trigger camera tay |
| --- | --- |
| ![agentview](egl_gpu1_verification_20261019/snapshot/trigger_0/agentview.png) | ![eye-in-hand](egl_gpu1_verification_20261019/snapshot/trigger_0/robot0_eye_in_hand.png) |

Đây là ảnh raw chưa xoay 180° theo preprocessing train. Files máy đọc: `egl_recovery_summary_20261019.json`; logs từng process trong `egl_gpu1_verification_20261019/`; kernel evidence `nvidia_kernel_graphics_20261019.log`; tests `render-gate-final-tests.xml`. Production queue vẫn dừng, chưa tự chạy lại train.
