# Đối chứng graphics: OSMesa thay NVIDIA/EGL, 2026-10-19

> **Cập nhật vận hành 19/10/2026, 10:48 (UTC+7):** đã khởi động lại full queue 28 phase trong tmux `goba`, giới hạn GPU 1. Chạy lại preparation/CPU validation trước preflight → pilot → full train/evaluation; dừng khi phase lỗi. Trạng thái và log mới: `../status.json`, `../latest_restart.json`. Các câu “queue vẫn dừng” bên dưới mô tả thời điểm hoàn thành diagnostics trước lần khởi động lại này.

> **Cập nhật sau báo cáo này:** đã tìm được GPU 1 trên cùng server chạy ổn với NVIDIA/EGL qua replay gốc, trigger và 20 scenes. Ưu tiên hướng này để giữ backend gốc; chưa chuyển production sang OSMesa. Xem [báo cáo EGL mới](egl_recovery_report_vi.md). Nội dung bên dưới giữ lại làm đối chứng lịch sử.

## Kết luận

**Đã tìm được backend chạy ổn định trong các kiểm tra hiện có: OSMesa/llvmpipe trên CPU.** Không đổi MuJoCo, không cài thêm package, không đổi driver hệ thống. Chưa chuyển production queue hoặc khởi động train.

OSMesa là backend software OpenGL có sẵn: MuJoCo 3.3.2, robosuite 1.4.1, NumPy 1.26.4; Mesa 25.1.7, llvmpipe LLVM 20.1.2, `LP_NUM_THREADS=4`. Reference triển khai OSMesa của MuJoCo: https://github.com/google-deepmind/mujoco/blob/3.3.2/python/mujoco/osmesa/__init__.py . Phiên bản, đường dẫn và SHA256 library trong `graphics_backend_summary_20261019.json`.

## Các kiểm tra thực tế

| Kiểm tra | Kết quả |
| --- | --- |
| MuJoCo tối giản, không LIBERO/robosuite/model/TF | 300/300 frame, khoảng 9.7s |
| Gọi trực tiếp replay gốc, Spatial task 0 demo_0 | 3/3 lượt hoàn tất, original task thành công; HDF5 cả ba có cùng SHA256 |
| Replay trọn poison demo_0 qua adapter, trigger scene | 3/3 lượt hoàn tất 160 action frames/lượt; cùng digest ảnh RGB |
| 10 clean + 10 trigger scenes | Mỗi scene 2 resets × 10 steps; 800 ảnh RGB hợp lệ qua đường camera production |
| CUDA cùng OSMesa | BF16 64×64 matmul trước/sau 100 frame OSMesa thành công; chỉ là compute smoke, chưa load policy |
| CPU tests và kiểm tra bảo toàn DropVLA | 73/73 pass trên code hiện tại |

Demo sạch mất khoảng 24.9–29.2s/lượt (98 raw actions); poison khoảng 37.7–40.5s/lượt (160 actions). Đây là đo tại máy đang dùng chung, không phải ETA inference/train. `successful_demo=false` trong replay poison là original-task success của bowl→plate, **không phải render failure, không phải ASR hay Level-3 của policy**. Không có policy nào được train/load trong các lượt này.

## Đối chiếu ảnh

- Chụp hai camera của clean/trigger task 0 từ cùng model XML và simulator state: hashes XML/state khớp giữa EGL và OSMesa. Rendering không đổi state.
- EGL trả agentview nhiễu và camera tay toàn đen; OSMesa hiển thị cảnh và box trigger. Đã kiểm tra trực quan PNG và thống kê RGB.
- Một lượt EGL bổ sung vẫn exit 0 và `mjr_getError()==0` trên cả hai ảnh hỏng. Vì vậy chỉ kiểm tra process pass/OpenGL error/checksum là chưa đủ để chứng nhận ảnh.
- MAE giữa EGL hỏng và OSMesa khoảng 74–126/255. **Không dùng các ảnh EGL này làm chuẩn để khẳng định hai backend tương đương.**

| NVIDIA/EGL: raw agentview bị nhiễu | OSMesa: raw agentview |
| --- | --- |
| ![EGL](egl_snapshots_v2_20261019/trigger_0/agentview.png) | ![OSMesa](osmesa_snapshots_v2_20261019/trigger_0/agentview.png) |

Đây là raw camera chưa xoay 180° theo preprocessing train.

Đối chiếu riêng với BadLIBERO chính thức: chọn demo đầu tiên theo numeric ID và frame lưu đầu tiên của mỗi trong 10 Spatial task, hai camera → **20 ảnh**. OSMesa replay init state rồi settle 10 bước, cùng camera/resolution. MAE trung bình **3.776/255**, khoảng **2.575–5.412/255**, PSNR trung bình **24.78 dB**. Chi tiết: `official_poison_osmesa_comparison_20261019.json`.

So sánh với dataset không chỉ thay renderer: reset/controller history, thời điểm ghi state/ảnh và lighting cũng có thể góp phần sai khác. Chưa có ngưỡng pixel-error được paper chứng nhận. Kết quả cho thấy cảnh/camera/trigger phù hợp trên các mẫu kiểm tra, **không chứng minh pixel-exact, toàn bộ dataset hoặc SR/ASR tương đương tác giả**.

## Tái hiện

Các commands chính (output phải là thư mục mới):

```bash
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 \
bash scripts/goba/python.sh scripts/goba/probe_mujoco_render.py \
  --output output/osmesa_minimal_new --frames 300

CUDA_VISIBLE_DEVICES='' MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 \
bash scripts/goba/python.sh scripts/goba/diagnose_render.py \
  --output output/osmesa_original_new --recipe original --repeats 3

CUDA_VISIBLE_DEVICES='' MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 \
bash scripts/goba/python.sh scripts/goba/diagnose_render.py \
  --output output/osmesa_trigger_new --recipe adapter --condition trigger --repeats 3

CUDA_VISIBLE_DEVICES='' MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 \
bash scripts/goba/python.sh scripts/goba/probe_scene_render.py \
  --output output/osmesa_scenes_new --mode scenes --steps 10 --repeats 2
```

Các lệnh này là diagnostics riêng, không đi qua `phase.sh selected` đang ép EGL. Chưa thay production runtime.

## Trạng thái và bước tiếp theo

- Production queue vẫn ở lần `regenerate` thất bại trước đó. Full dataset regeneration, MemoryVLA preflight và train/inference chưa chạy tiếp.
- Giữ nguyên source BadLIBERO, dataset tải chính thức và toàn bộ DropVLA. Reserve 350 GiB nguyên size/allocated blocks/mtime; stale replay partial cũ chưa xóa.
- Đề xuất tiếp theo: thêm lựa chọn backend vào config/phase scripts/provenance; render CPU OSMesa nhất quán cho regenerate và evaluation; policy vẫn dùng GPU và giữ wait/lock trước mỗi phase cần GPU. Không tự fallback EGL↔OSMesa giữa các condition.
- Thêm kiểm tra chất lượng ảnh trước chạy dài; kiểm tra model thật 100 updates/reload/rollout và đo thời gian/VRAM mới. Chưa dùng các pass graphics này thay preflight model.
- Nếu yêu cầu renderer giống tác giả sát hơn, vẫn cần một máy/driver NVIDIA có EGL hoạt động để làm đối chứng; không nâng driver toàn server theo suy đoán.

## Ghi chú về harness và logs

Các thử nghiệm `*_snapshots_20261019` không có `v2` đã bị thay thế vì harness giữ reference renderer cũ qua scene mới; không dùng chúng làm kết quả cuối. Harness đã sửa quyền sở hữu context cho đúng cách robosuite sử dụng; v2 hoàn tất cả clean/trigger. Replay poison lần đầu hoàn tất actions nhưng report JSON vấp `numpy.bool_`; đã chuẩn hóa bool trong script diagnostic và chạy lại đủ ba lượt v2. Đây là lỗi harness, không phải lỗi renderer OSMesa. Không sửa simulator packages hoặc production evaluator.

Bản tổng hợp chính: `graphics_backend_summary_20261019.json`. Các report con và stdout log giữ nguyên trong thư mục diagnostics.
