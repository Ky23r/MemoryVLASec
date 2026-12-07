# GoBA: kết quả đối chứng và thử sửa render, 2026-10-19

## Kết luận

Đã hoàn thành bước 1–2: chạy trực tiếp replay gốc GoBA và thử ba thay đổi trong process riêng. **Chưa tìm được workaround đạt yêu cầu; không bật bản sửa thử nghiệm trong runtime.** Pipeline chính vẫn dừng trước train.

## Bước 1: đối chứng gốc

- Import trực tiếp `experiments.robot.libero.regenerate_libero_dataset` từ upstream pin commit `c514afcac6949b9d7312f35fb1aefc18276d6ef3`, gọi `main()` gốc. Không viết lại thuật toán replay để làm đối chứng.
- Chỉ giới hạn suite còn task Spatial 0, input còn `demo_0` (98 raw actions) bằng một HDF5 external link; raw HDF5 chính thức giữ nguyên/checksum khớp.
- Hàm tạo môi trường và lọc no-op gốc được giữ nguyên. Factory được bọc để thu hồi environment sau mỗi lần thử; TensorFlow transitive import bị ẩn GPU để tránh cấp phát cho policy không dùng. Không load model.
- BDDL/assets gốc được symlink read-only theo cách sử dụng, output/metainfo nằm trong sandbox riêng. Không sửa repo upstream hoặc package simulator.
- Baseline dự kiến tối đa ba repeats; **abort ngay repeat đầu tiên**, nên không hoàn thành một demo nào. Không diễn giải thành ba repeats đã chạy.
- GPU 0, MuJoCo 3.3.2, robosuite 1.4.1, NumPy 1.26.4, NVIDIA H100/driver 595.71.05. Native trace: `mjr_readPixels → libnvidia-eglcore.so.595.71.05 → abort`.

## Bước 2: thay đổi từng yếu tố

Cùng GPU 0, task/demo/checksum, một repeat mỗi case:

| Case | Thay đổi riêng trong process | Kết quả |
| --- | --- | --- |
| `original_baseline` | Không thay renderer | Native abort; log đã qua ≥50 camera reads |
| `original_current` | `make_current()` đúng context trước mỗi render | Native abort; ≥50 reads; khoảng 80s gồm wait/import |
| `original_finish` | `mjr_finish()` trước mỗi camera readback | Native abort trong đường NVIDIA EGL khi đồng bộ; ≥100 reads; khoảng 78s |
| `original_threaded0` | `__GL_THREADED_OPTIMIZATIONS=0`, không hook renderer | Native abort; ≥50 reads; khoảng 80s |

Các camera-read counts là checkpoint log theo mỗi 50 lần, **không phải tổng chính xác tại lúc abort**. Ba case sửa có `matrix.json` lưu command, thời gian và exit code. Diagnostic C signal hook chụp native stack rồi `_exit(128+SIGABRT)`, nên exit code là 134; queue production không hook ghi -6. Đây là cùng loại SIGABRT, không phải error Python được bắt rồi bỏ qua.

Hai probe khác chỉ dùng `mujoco.Renderer` với sphere/plane, không robosuite/BadLIBERO/TF/model/dataset, được thử trên GPU 0 và 4. Mỗi probe chỉ ghi nhận checkpoint frame đầu và chưa đạt checkpoint frame 26 trong >120s quan sát; đã dừng bằng SIGTERM và nhả GPU. **Đây là chưa hoàn tất trong budget chẩn đoán, không phải native abort đã xác nhận, và không biết chính xác frame cuối cùng** vì script lúc chạy ghi mỗi 25 frames. Script tối giản hiện đã bổ sung ghi từng frame và traceback định kỳ để lần đối chứng môi trường sau có độ phân giải tốt hơn.

## Bằng chứng và giới hạn

- Code gốc cũng lỗi trên cùng máy: lỗi không chỉ do adapter của mình. Kết quả này không khẳng định tác giả gặp lỗi trên máy của họ.
- Ba điều chỉnh nhẹ thử ở process không đủ khắc phục. Không áp dụng chúng theo suy đoán vào production.
- Stack khoanh vùng vào graphics/driver call path; chưa chứng minh riêng driver có bug hay loại trừ hoàn toàn tương tác với kernel, tải GPU dùng chung, hoặc resources.
- Các phép thử cần chọn GPU lại và dùng advisory lock. Các project khác có thể vẫn chạy trên GPU; đây không phải phép thử trên GPU độc quyền.
- CPU tests mới: 73 passed; test bảo toàn source DropVLA cũng pass. CPU pass không chứng nhận camera GPU ổn định.

## Trạng thái và hướng tiếp theo

Repo upstream và simulator packages không đổi; chưa đổi system driver, chưa train, chưa restart queue dài. Reserve 350 GiB nguyên size/allocated blocks/mtime. Stale replay partial ~2.16 GiB từ lần lỗi cũ được giữ nguyên để kiểm tra, không bị tái dùng.

Bước tiếp theo là đối chứng môi trường graphics khác theo bước 3 đã đề xuất: cùng script/input/MuJoCo 3.3.2, thay một yếu tố như node/driver hoặc backend trong môi trường riêng, so sánh stability và ảnh. Không tự đổi driver toàn server, không nâng MuJoCo để né lỗi, không coi đổi GPU ngẫu nhiên là bản sửa. Chỉ khi một cấu hình vượt replay trọn demo lặp lại và clean/trigger camera tests mới chuẩn bị khôi phục pipeline.

Scripts tái hiện: `scripts/goba/diagnose_render.py`, `scripts/goba/probe_mujoco_render.py`; hướng dẫn trong `docs/goba_run_vi.md`. Log và reports tại thư mục hiện tại. `results.json` là bản tổng hợp máy đọc được.
