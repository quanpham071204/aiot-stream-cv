# T052-A — cấu hình chốt trước phép đo cuối (2026-12-02)

- Phạm vi: lọc kết cấu tùy chọn trong `foam.py`; CLI chọn tập/báo hai nhãn; không push.
- Chia cố định: `scripts/foam_t052_dev.txt` (14), `foam_t052_holdout.txt` (15).
- Baseline `9e80d44`: MAE Claude/Gemini dev 8.350/5.836; holdout 13.740/11.113.
- Video baseline chạy một lần với `--warmup 10 --analyze-fps 2`: toàn tập MAE 5.1;
  7 mặt nạ MAE 6.786, IoU trung bình 0.428943; không xem kết quả từng clip.
- Đã thử đúng 6 cấu hình trên dev; chi tiết, MAE/bias ở `scripts/foam_t052_trials.json`.
- Chọn C4: `texture_min_std=3`, high-pass 3x3, độ lệch chuẩn 9x9; giữ white/shadow và V>=220.
- Dev MAE Claude/Gemini C4: 8.064/6.193. Chỉ cải thiện nhỏ với nhãn mục tiêu, nhãn Gemini xấu hơn.
- Mặc định `None` (tắt) để giữ hành vi API; phép đo cuối bật rõ `--texture-min-std 3` cho ảnh và video.
- Pytest trước chốt: **237 passed, 3 skipped** (210 cũ + 27 mới); 3 skip là clip regression tùy chọn.
- Review đã sửa lỗi tràn khi bình phương ngưỡng cực lớn; nhận ngưỡng hữu hạn trong (0,255].
- Không sửa nhãn, ROI, manifest. Không xem ảnh/overlay giữ lại hoặc từng clip test trong lúc chỉnh.
- Chốt code/commit trước khi đo holdout và video lần cuối; sau đó chỉ viết báo cáo ở AI/_nhom.
- Bằng chứng cục bộ: `output/t052/` (ảnh/CSV dev, baseline tổng, log pytest/video).
- Báo cáo kết thúc: `D:/Hoc/261/AI/_nhom/cho-claude/T052-A-ketqua.md` (PASS/FAIL sau đo cuối).
- Python venv chỉ định không chạy do quyền sandbox; dùng Python 3.12.14 có sẵn của Codex
  với `PYTHONPATH` trỏ site-packages venv project; `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`.
- Temp pytest dùng đường dẫn ASCII trong `D:/Hoc/261/AI/_nhom/`; không cài thêm package.
- Codex A sửa analyzer, chọn cấu hình, đối chiếu số liệu; subagent **gpt-6.1-terra** sửa CLI/tests và review.
- Quota trước/sau: **không xác định** (không có công cụ usage); không đổi model chính, không gọi API trả phí.
- Giới hạn: chưa giải quyết đầy đủ bọt gân mảnh/bong bóng vàng lớn; bảo vệ vùng trắng vẫn có thể giữ chói.


# T053-A — cấu hình chốt trước đo giữ lại/video, 2026-12-02

- Bỏ C4 tại `0368b1c`: 218 passed, 3 skipped; 29/29 mask mặc định khớp `9e80d44`.
- Đúng 8 cấu hình C1–C8, chỉ dùng 14 ảnh dev; chi tiết `scripts/foam_t053_trials.json`.
- Chọn C8: top-hat L Gaussian3, cỡ 7/15/31, contrast max(24, .08L), S<=80;
  bỏ ứng viên chói S<=20/V>=248/vùng<=20px; Otsu gap>=50, separability>=.60,
  trọng số mode .02–.98; bảo vệ lớp kín >=.85 với chroma; blend ngưỡng .5.
- Dev MAE ref_claude 8.350 -> 5.464; ref_pct 5.836 -> 7.793. Không dùng ROI ngoài mặt nước để chọn ngưỡng.
- Bổ sung test nước nâu/gân kem, bọt kín, gân mảnh nước đen, chói, ảnh8x8, polygon/exclude, calibration.
- Review Terra phát hiện ảnh ngoài polygon ảnh hưởng top-hat sát biên: sửa nearest-valid extension,
  thêm test hồi quy; không đổi hằng số và dự đoán dev không đổi.
- Đã chạy clip dev 1–4 qua pipeline, 10 warmup/2fps, có ảnh trước/sau. Chưa có mask chuẩn dev;
  tăng coverage tối đa lần lượt 3.9/2.9/2.2/3.8 điểm chưa chứng minh mọi pixel mới là bọt.
- Chốt mặc định True để kiểm thử triển khai. Nếu bất kỳ tiêu chí giữ lại/video FAIL,
  chỉ đổi default False trong commit riêng, không chỉnh ngưỡng hoặc đo lại giữ lại/test.
- Đây là lần dùng thứ hai của tập giữ lại (lần đầu T052); baseline giữ lại chỉ xem tổng.
- Sau commit chốt: đo giữ lại đúng một lần và video test đúng một lần; montage tạo sau cả hai.
- Không đổi nhãn/ROI/manifest/labels; không push. Temp ngoài repo; output dưới output/t053.
- Codex A sửa analyzer/chọn cấu hình/kiểm chứng; gpt-6.1-terra bỏ CLI C4, thêm CLI/tests, review.
- Quota trước/sau không xác định, không có công cụ usage; không cài thêm package.
- Chưa kiểm camera thật/luồng dài/hiệu năng chuẩn hóa; không có bộ dò riêng bong bóng vàng lớn.


## Kết quả T053-A sau phép đo cuối
- PASS đủ 4 tiêu chí: holdout MAE Claude 13.740 -> 7.940, ΔAE xấu nhất +7.1;
  7 mask video MAE 6.786 -> 6.986 (+.200), IoU .428943 -> .441372; 233 passed/3 skipped.
- Giữ `surface_refine=True` mặc định đúng cấu hình chốt da01738, không sửa code sau đo cuối.
- Video toàn tập hồi quy 5.1 -> 6.9; g06 MAE 5.3 -> 6.1, g12 .1 -> .4;
  g07/g08/g11 xấu hơn. PASS chỉ theo ngưỡng đề, chưa chứng minh cải thiện tổng quát.
- Dev MAE ref_pct tăng 5.836 -> 7.793 dù ref_claude giảm. Chưa giải quyết hết chói/bong bóng vàng lớn.
- Đã tạo output/t053/truoc_sau.jpg sau phép đo cuối: 15 holdout +14 dev, mỗi hàng mặt bể/trước/sau.
- Báo cáo <=60 dòng: AI/_nhom/cho-claude/T053-A-ketqua.md; chờ Codex B/Claude duyệt.
- Quota sau không xác định; không push. Không đo lại holdout/video test để chỉnh.

## T054-A — chốt ứng viên trước phép đo cuối (2026-12-02)
- Baseline 03fe36c: dev MAE Claude/ref_pct 5.464/7.793; synthetic 70% bóng chỉ còn30%.
- C1 dùng mật độ ứng viên màu trước local filter, bỏ ràng buộc mode sáng>=50%; loại vì khôi phục ô nước nâu trong unit test.
- Chọn C2: guard dense>=.85 trên cả hai mode/chroma gap<5; chỉ khôi phục ứng viên S<=80, giữ hiệu chuẩn nước.
- Dev14 MAE Claude/ref_pct5.257/7.329; synthetic bóng50–80% đều100%, có/không local filters; bộ test mới có dải tối và hiệu chuẩn.
- Hai test ngưỡng local cũ dùng surface_refine=False để kiểm riêng local filter; giữ kiểm tra ô nước nâu và thêm assertion refinement giữ bóng.
- Chỉ thử2/6 cấu hình, ghi scripts/foam_t054_trials.json; source từng trial và masks dưới output/t054.
- Chốt trước khi đo holdout/video test đúng một lần. Nếu bất kỳ tiêu chí FAIL, chỉ tắt mặc định surface_refine trong commit riêng.
- Codex A sửa analyzer/đo/đối chiếu; gpt-6.1-terra tests/review, gpt-6.1-sol chuẩn bị render artifact. Quota trước/sau không xác định (không có usage).
- Không sửa ROI/nhãn/manifest/splits; không push. Chưa kiểm camera thật/luồng dài/hiệu năng chuẩn hóa; shadow guard vẫn là heuristic.

## T054-A — kết quả phép đo cuối và fallback
- KẾT QUẢ: FAIL. Chốt17b3c5b trước đo; đúng1 lượt holdout và1 lượt video, không chỉnh lại ngưỡng sau đo.
- Synthetic70% bóng30→100%; holdout MAE Claude8.300<=8.5, ref_pct6.273; không ảnh nào xấu>10 so9e80d44.
- Video ứng viên C2 khớp T053: MAE7 mask6.986>6.8, IoU TB.441372; g08 vẫn.622 so baseline.824, không đạt cổng từng clip.
- g06 MAE/max6.1/15.0 và g12.4/.7 không tăng soT053; bốn clip dev khớp T053, pytest ứng viên245 passed/3 skipped và Ruff đạt.
- Theo đề, chỉ đổi mặc định surface_refine=False sau đánh giá. Chức năng C2 còn opt-in, số/masks T054 trong artifact là C2 bật.
- Guard dense ứng viên không sửa được lớp bọt chưa đạt mật độ. Không dùng kết quả test để chỉnh tiếp; cần dữ liệu dev mới trước cải tiến tiếp.
- Ảnh đối chiếu output/t054/video_7mask.jpg(7×4), truoc_sau.jpg(29×3) dựng từ mask đã lưu, không chạy lại nhận diện/chấm điểm.
- Báo cáo AI/_nhom/cho-claude/T054-A-ketqua.md<=60 dòng, chờ B/Claude rà; quota sau không xác định. Không push.
- Bản giao mặc định False: pytest245 passed/3 skipped(44.29s), log output/t054/pytest_fallback.log; diff-check đạt.
- Đã xem preview cả hai montage; 21 IoU mask baseline/T053/C2 khớp JSON<1e-8, decode ảnh đủ7/29 hàng; output dùng ứng viên opt-in đã chấm.
