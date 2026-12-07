# Fine-mixing recorded resource measurements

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
