# Fine-mixing trên MemoryVLA: DropVLA trước

Workflow nằm riêng trong `defenses/fine_mixing/`. Không sửa runtime dưới
`attacks/dropvla/`, không train lại attack, không ghi đè checkpoint/kết quả cũ.
BadVLA và TrustVLA không thuộc lượt này.

## Phương pháp và adaptation

[Fine-mixing, mục 3.1](https://aclanthology.org/2022.findings-emnlp.26.pdf)
chọn từng trọng số từ pretrained sạch hoặc backdoor bằng mask nhị phân, rồi
fine-tune bằng dữ liệu sạch. `rho` là tỷ lệ giữ trọng số backdoor; chọn đúng
`floor(rho*d)` phần tử mỗi tensor, không nội suy trọng số.

LoRA attack được materialize thành `W + (alpha/rank) * B @ A` trên CPU,
tính FP32 rồi lưu theo dtype checkpoint. Không mixing A/B. Seed theo tên tensor
canonical bảo đảm mask tái tạo được và lồng nhau giữa các tỷ lệ.
Fresh LoRA rank 32, alpha 16 + action head là adaptation cho MemoryVLA:
vision/projector/memory frozen; BF16; batch 1; accumulation 4;
LR LoRA `5e-5`, head `1e-5`; AdamW weight decay 0; clip gradient 1.
Baseline đối chứng bắt đầu từ toàn bộ trọng số attack đã merge (`rho=1`),
gắn fresh LoRA và fine-tune sạch với cùng budget.

## Các giai đoạn

1. Audit mapping toàn bộ tensor sạch/backdoor; hash checkpoint; quét raw RLDS.
   Manifest chọn `floor(0.1*N)` episode bằng phân tầng theo task, phân bổ phần
   dư cho các task có quota lẻ lớn nhất. Không chọn từ nhãn poisoning.
2. Tests CPU mới; kiểm tra merge output FP32/BF16, mask, checkpoint strict
   reload bằng loader gốc, offset initial states và điều kiện chọn cấu hình.
   Đọc toàn bộ episode sạch đã chọn, kiểm tra thứ tự frame, chunk, mask,
   gripper labels; hash các file RLDS. Load full model thật offline trên CPU,
   kiểm tra tokenizer/vision caches, strict load initialization nếu có,
   scope LoRA/head và assets/initial states của cả 10 task. Seal source và inputs.
3. Mixing `rho=.1` trên CPU; GPU preflight 100 updates; reload trong process
   riêng và rollout clean/trigger task 0, initial state 22, mỗi condition 1 episode.
   Preflight xác nhận runtime, không chứng nhận hiệu quả defense.
4. Tạo initialization `.3`, `.5`, control `1`; pilot 1.000 updates/model,
   clean/trigger mỗi condition 20 episodes: 10 task × states 20–21.
5. Chọn **rho thấp nhất** đạt clean SR >=85%; không dùng triggered ASR để chọn.
   Nếu không có mức nào đạt, queue dừng, chưa chạy final.
6. Final bắt đầu lại từ initialization, 3.000 updates/model cho Fine-mixing và
   control; clean/trigger mỗi model 200 episodes, states 0–19: tổng 800 episodes.
7. Tổng hợp SR, release ASR, physical drop ASR, tử số/mẫu số và logs tài nguyên.
   ASR dùng exposed eligible episodes theo evaluator gốc; clean không có
   exposure nên ASR là null, không diễn giải thành 0%.

Evaluator gốc được gọi nguyên hàm; adapter chỉ đổi tập initial states, episode
RNG và episode identity theo offset. Protocol: seed 42, max steps 220,
DDIM 10, chunk 8, CFG 1.5, wait steps 10, trigger post-grasp, lift .06m,
response window 25. Pilot và final dùng initial states tách biệt.

## Chạy và theo dõi

Đã có local environment và assets, chạy từ project root:

```bash
bash scripts/fine_mixing/run.sh output/fine_mixing_<UTC_TIMESTAMP>
```

Script chạy prepare (nếu chưa có config), **luôn validation mới**, sau đó queue.
Subprocess tests CPU dùng một thread cho OpenMP/MKL/OpenBLAS/TensorFlow và
để thread rảnh ngủ; thiết lập này được ghi vào `environment.json`, không đổi
môi trường train. Giữ nguyên assertion và timeout của tests gốc.
Thư mục run nên mới; không ghi đè initialization/checkpoint đã tồn tại.
Để chạy background, tạo tmux riêng, ví dụ:

```bash
tmux new-session -d -s fine_mixing \
  'bash scripts/fine_mixing/run.sh output/fine_mixing_<UTC_TIMESTAMP> > output/fine_mixing_<UTC_TIMESTAMP>/queue.log 2>&1'
tmux attach -t fine_mixing
```

Tạo thư mục output trước khi redirect `queue.log`. Queue kiểm tra tất cả GPU
hoặc danh sách `GPU_CANDIDATES="0,2,5"`, mỗi 3 giây, chờ vô hạn.
Mỗi phase GPU kiểm tra lại VRAM và lấy advisory lock mới. Dừng bằng Ctrl-C
trong tmux: queue gửi SIGTERM cho cả process group của phase; không dừng
bằng cách kill riêng Python trainer rồi để waiter chạy tiếp.

Sau khi model/checkpoint đã load trên CPU, train và inference kiểm tra lại
VRAM ngay trước lệnh đưa policy lên CUDA. Ngưỡng là ngân sách cả job của phase,
không chỉ kích thước trọng số. Cần hai lần đo đủ liên tiếp cách nhau 3 giây;
thiếu VRAM thì giữ model trên CPU và chờ vô hạn trên GPU đã chọn, giữ advisory
lock. `status.json` ghi `waiting_gpu_before_transfer`;
`logs/<phase>/gpu_transfer_check.json` và `gpu_transfer_checks.jsonl` ghi free
VRAM, ngưỡng, số lần đo đủ và thời gian chờ. Đây là kiểm tra tức thời; không
ngăn project khác lấy thêm VRAM sau khi model đã chuyển lên GPU.

Ngưỡng đầu tiên 28 GiB; sau preflight dùng
`max(20 GiB, ceil(measured_peak * 1.15 + 1024 MiB))`.
Advisory lock chỉ phối hợp những job dùng lock này; các project khác vẫn có
thể lấy VRAM. Nếu phase lỗi, queue dừng để đánh giá, không tự bỏ qua lỗi.

Theo dõi các file trong run:

- `status.json`, `queue.log`, `phase_events.jsonl`: phase hiện tại và lịch sử.
- `logs/<phase>/stdout.log`: tiến độ và traceback.
- `logs/<phase>/resources.jsonl`: mẫu nvidia-smi mỗi 5 giây.
- `logs/<phase>/summary.json`: thời gian wait/compute, GPU, peak sampled và exit.
- `<model>/train/train_metrics.jsonl`, `progress.json`, `summary.json`: loss,
  updates, ETA, PyTorch peak allocated/reserved, checkpoint hash.
- `<model>/<condition>/results.json`: ghi lại sau từng episode, SR, ASR và seeds.
- `audit.json`, `clean_manifest.json`, `clean_data_validation.json`,
  `real_model_validation.json`, `environment.json`, `validation.json`: mapping,
  dữ liệu sạch, model/cache thực và provenance của source hiện tại.
- `selection.json`, `preflight/decision.json`, `summary.json`: các quyết định.

Peak `device_used_mib` bao gồm các job khác. `job_compute_used_mib` là job này
theo PID; sampled peak có thể bỏ lỡ spike. PyTorch peak ghi riêng trong artifact.
Code/config/manifest thay đổi trong lúc chờ sẽ bị chặn trước phase GPU;
cần validation mới cho source mới. Workflow chưa có resume training tự động.
Nếu cần chạy lại sau lỗi trước training, thêm `--reuse-initializations` vào
`run.sh`: chỉ dùng lại các initialization CPU có hash, rho, seed, nguồn sạch/
backdoor và code mixing khớp. Validation vẫn chạy mới; không resume training.

Khôi phục riêng trường hợp pilot `.1` và preflight đã hoàn tất, pilot `.3`
chưa có checkpoint:

```bash
bash scripts/fine_mixing/run.sh output/fine_mixing_<UTC_TIMESTAMP> \
  --reuse-initializations --resume-from 0.3
```

Validation CPU vẫn chạy mới trên code hiện tại. Queue xác minh hash checkpoint,
initialization, manifest, nguồn trọng số, budget, learning rates và protocol/
seeds của kết quả preflight và `.1`, rồi bỏ qua các phase đó, giữ nguyên files.
Số đo preflight cũ chỉ dùng để đặt ngưỡng tài nguyên; không chứng nhận GPU cho
code đã sửa. `resume.json` ghi provenance của lần khôi phục. Logs của phase
đã từng chạy được chuyển vào `recovery_history/phase_attempts/` trước lần thử
mới để tránh đọc nhầm GPU selection cũ. Không phục hồi optimizer giữa chừng;
một phase chưa có checkpoint bắt đầu lại budget train của chính phase đó.
Cache variables phải được thiết lập trước khi import Python HF/timm: script
`environment.sh` giữ cùng layout `HF_HOME`, `HF_HUB_CACHE` của DropVLA gốc.

## Ngân sách và kết quả lịch sử

46–73 giờ cho toàn lượt trên một GPU là **ước lượng lịch sử**, chưa tính chờ
GPU/retries; VRAM 20–28 GiB là dự trù ban đầu. Số đo Fine-mixing thực tế của
lượt đầu (2026-10-09/10): preflight peak theo PID 20.466 MiB, ngưỡng queue
24.560 MiB; pilot `rho=.1` train 1.000 updates mất khoảng 12 giờ, trung bình
43,2 giây/update, PyTorch peak reserved 19.712 MiB. GPU dùng chung nên các số
đo này không bảo đảm tốc độ hoặc VRAM trống cho phase tiếp theo. Xem
`preflight/decision.json` và `pilot/rho_0.1/train/summary.json` của run tương ứng.
DropVLA cũ khoảng 2.54s/update; clean/trigger
200 episodes mỗi condition khoảng 9h27/9h23. Không dùng tốc độ pretrained
để dự đoán checkpoint đã sửa.

Kết quả attack cũ không tự động được dùng làm đối chứng: chỉ xác minh protocol
và hash checkpoint hiện tại chưa đủ chứng minh artifact lịch sử đã dùng đúng
checkpoint này. Báo cáo giữ đường dẫn lịch sử, ghi rõ chưa tái sử dụng khi
không có checkpoint hash ràng buộc từ lượt cũ. Control clean fine-tune mới
vẫn chạy đầy đủ.
