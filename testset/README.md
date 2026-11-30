# Tập test cố định

Khóa ngày 30/11/2026, theo góp ý của đại diện industry:
- Tách tập test **theo nguồn**, tức theo ảnh gốc hoặc video gốc. Khung cắt từ cùng một video, hay các bản augment của cùng một ảnh, không bao giờ nằm ở cả hai phía train và test.
- **Ảnh augment không được vào tập test.**
- Mọi model và mọi analyzer đều báo kết quả trên cùng tập này, bằng cùng một script, để so sánh được với nhau.

## Quy tắc

1. Mỗi video chỉ được nằm ở **một** phía. `dev` là các clip đã dùng để chọn ngưỡng; `test` là các clip chưa từng dùng để chỉnh gì.
2. **Không chỉnh ngưỡng dựa trên kết quả test.** Nếu cần chỉnh, chỉnh trên clip dev, rồi chạy lại test đúng một lần để báo cáo.
3. Không xóa hay đổi clip đã có trong `test`. Có video mới (ví dụ video bể thật thầy gửi) thì **thêm** một mục mới, ghi ngày thêm vào. Mỗi video là một mục, không cắt một video ra hai phía.
4. Mỗi kết quả báo cáo phải ghi: ngày khóa tập test (`frozen`), `analyze_fps`, model và ngưỡng.

## Nội dung

| Đường dẫn | Là gì |
|---|---|
| `manifest.yaml` | Danh sách clip dev và test. Mỗi clip test có vùng đo, cấu hình analyzer, vùng vật lạ và nhãn |
| `frames/<clip>/<giây>.jpg` | Khung hình tại các mốc cần gán nhãn (đã khử rung, đúng khung mà analyzer thấy) |
| `labels/<clip>/<giây>.json` | Nhãn vùng bọt dạng labelme (chưa có; xem mục Gán nhãn) |

Tập test hiện có 8 clip (clip 5–12 trong `data/gemini/`), đều là clip do AI tạo:

| Mục | Kiểm tra gì |
|---|---|
| `g05_bot_lan`, `g09_suc_khi_bot_kem` | Bọt lan dần từ bể sạch |
| `g06_nang_choi`, `g12_khong_bot` | Báo sai trên bể (gần như) sạch: nắng chói, trời phản chiếu |
| `g07_bot_xam`, `g08_bot_vang_day`, `g11_u_am` | Bể có bọt từ đầu: bọt xám, bọt vàng dày, trời âm u |
| `g10_camera_lia` | Camera lia và zoom |

Cả 8 clip đều không có vật lạ và không tràn, nên phần vật lạ và tràn ở đây chỉ đo **báo sai**.

**Nhãn hiện tại là tạm thời:** `foam_pct` là % bọt Claude ước lượng bằng mắt tại 6 mốc mỗi clip (`source: claude_eye`), chưa phải nhãn chuẩn. Khi có file mask trong `labels/`, script dùng mask thay cho số ước lượng.

## Chạy đánh giá

Chạy từ thư mục `aiot-stream-cv/`:

```
python scripts/eval_testset.py                                  # mọi khung
python scripts/eval_testset.py --analyze-fps 2                  # như bản MVP
python scripts/eval_testset.py --analyze-fps 2 --model models/rac-noi/rac-noi_n640.pt --conf 0.2
```

- Kết quả ghi vào `output/eval/ket_qua.md` và `ket_qua.json` (đổi thư mục bằng `--out`).
- Mỗi clip chạy qua đúng `SourcePipeline` như `run.py`: cùng bộ khử rung, analyzer, luật vùng và logic `analyze_fps`.
- Giá trị được chấm tại mỗi mốc là kết quả phân tích gần nhất **trước hoặc tại** mốc đó, tức là con số dashboard đang hiện lúc ấy.
- Chỉ số: MAE và sai lớn nhất của % bọt (điểm %), IoU vùng bọt (khi có mask), số sự kiện tràn đúng/sai/sót (sai lệch thời gian cho phép 2 s), số sự kiện vật lạ so với số vật thật.

Kết quả ngày 30/11/2026 (nhãn tạm, xem trên):

| Cấu hình | MAE bọt trung bình | Ghi chú |
|---|---|---|
| Mọi khung | 5,2 điểm | Giống số trong `docs/demo/5-10_bot_danh_gia.md` |
| `--analyze-fps 2` | 5,2 điểm | Phân tích 29/240 khung mỗi clip |
| `--analyze-fps 1` | 5,2 điểm | 19/240 khung |
| `--analyze-fps 2` + model vật lạ (model chạy mọi khung) | 5,2 điểm; 1 sự kiện vật lạ sai | Sự kiện sai ở `g05`: cụm bọt trào từ ống (đã biết từ trước) |

Theo từng clip (mọi khung): g05 2,6; g06 5,6; g07 12,7; g08 2,8; g09 7,9; g10 8,6; g11 1,6; g12 0,1.

### Màu nước

```
python scripts/eval_water_colour.py
```

- Nhãn `water_colour` trong manifest là màu Claude nhìn bằng mắt. Với nước rất tối, mắt không phân biệt được đen hay xám đậm, nên chấp nhận cả hai tên.
- `white_ref` trong manifest là một mảng thành bể phía sau, dùng thay thẻ màu xám vì clip AI không có thẻ.

Kết quả ngày 30/11/2026:
- **Gọi đúng tên màu 7/8 clip.** Clip sai là `g09` (bể sục khí nước nâu): đo ra xám, vì nước tối và độ đậm màu 5,5, dưới ngưỡng 7.
- **Khi giả lập đổi ánh sáng** (vàng, xanh, đèn huỳnh quang, tối đi 0,4 lần, sáng lên 1,8 lần):
  - Có cân bằng theo thành bể: màu lệch ΔE 0,2–0,4 và giữ nguyên tên màu 100 %.
  - Không cân bằng: lệch ΔE 7,5–11,8, tên màu chỉ giữ được 15–89 %.

## Gán nhãn bọt (labelme)

1. Cài labelme trong venv: `pip install labelme`.
2. Mở `testset/frames/<clip>/`. Với mỗi ảnh, vẽ **polygon** quanh các vùng bọt, đặt nhãn `foam`.
3. Lưu file JSON cùng tên vào `testset/labels/<clip>/`, ví dụ `labels/g05_bot_lan/4.5.json`.
4. Chạy lại `eval_testset.py`. Cột "Nhãn" sẽ chuyển từ `claude_eye` sang `mask` và có thêm IoU.

% bọt được tính trong vùng `polygon` trừ các ô `exclude` của clip đó, cùng cách mà analyzer tính.
Ảnh xuất bằng `python scripts/eval_testset.py --export-frames`, chạy ở chế độ mọi khung.

## Bộ ảnh huấn luyện model (cho Đạt)

```
python scripts/split_by_source.py <thư mục ảnh> --test 0.15 --val 0.1 --out <thư mục splits>
```

- Ghi ra `train.txt`, `val.txt`, `test.txt`. Ultralytics YOLO đọc được trực tiếp: trong data yaml ghi `train: <splits>/train.txt`.
- Nguồn của mỗi ảnh được đoán từ tên file:
  - bản export Roboflow `IMG_12_jpg.rf.<mã>.jpg`;
  - khung cắt từ video `<video>_f0123` hoặc `<video>_frame12`;
  - bản augment có hậu tố `_aug3`, `-flip`, `_rot90`.
- Tên không theo các mẫu trên thì đưa vào file CSV (`file,group`) qua `--groups-csv`.
- Bản augment và bản trùng của nguồn thuộc test hoặc val bị **bỏ hẳn** (ghi vào `dropped.txt`), không đưa sang train, vì như vậy sẽ lộ nguồn test vào train.
- Script chia theo mã băm của tên nguồn, nên thêm ảnh mới về sau không làm nguồn cũ đổi phía.
- Script dừng với lỗi `LEAK` nếu có nguồn nằm ở cả hai phía.
