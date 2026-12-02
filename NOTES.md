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
