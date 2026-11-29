# Test tràn bể trên clip Gemini (29/11/2026)

Clip: `Downloads/gemini_generated_video_a862124a.mp4`. Video do Gemini tạo, dài 10 s, 1280×720.
Cảnh: bể sục khí đầy bọt, quay chéo từ trên cao. Có lớp phủ giao diện: đồng hồ góc trên phải, logo góc dưới phải, nút play ở khung đầu.

**Diễn biến tràn (xem bằng mắt):**
- Khoảng 3,6 s: nước bắt đầu tràn qua mép thành, tại khoảng x≈830.
- Khoảng 4,2–4,5 s: dòng nước chảy xuống mặt ngoài thành bể và chạm nền.
- 5–7 s: vũng nước loang rộng trên nền.
- Sau 7 s: vũng nhạt dần.

## Cách chạy

- **Tràn:** dùng analyzer `Overflow` của repo, giữ nguyên tham số mặc định:
  - báo khi ≥ 15 % vùng thay đổi, liên tục 3 khung;
  - tắt khi < 5 %.

  Vùng kiểm tra là mảng nền đất cạnh chân thành bể (khung vàng), học mốc từ 10 khung đầu khi nền còn khô. Analyzer chạy trên khung đã khử rung, vì camera trong clip rung tới 11 px.
- **Bọt:** dùng **cách đo theo màu của repo** (`foam.py`), không dùng v3. Lý do: bể đầy bọt ngay từ khung đầu nên không có mốc nước sạch để so. % bọt được tính trên đúng đa giác mặt nước.
- **Vật lạ:** YOLO `rac-noi_n640` kèm 3 bộ lọc như bản trước.
- Đồng hồ, logo và nút play được loại khỏi vùng đo.

## Kết quả

### Tràn: ✅ bắt đúng

| | Giá trị |
|---|---|
| Số sự kiện | **1**, lúc **4,71 s** |
| Vùng vượt 15 % lần đầu | 4,63 s |
| Độ trễ | khoảng 0,2–0,5 s sau khi nước chạm nền; khoảng 1,1 s sau khi nước bắt đầu tràn qua mép |
| Mức thay đổi cao nhất | 65 % (6,3 s) |
| Trước khi tràn (0–4 s) | 0–1 %, không báo sai |
| Cuối clip | 14 %, vẫn trên ngưỡng tắt 5 %, nên không bị tính thành sự kiện thứ hai |

### Bọt

Máy báo 51–57 % trong suốt clip. Ước lượng bằng mắt khoảng 55 %, tính cả vệt trắng lẫn bọt nâu dày dọc thành. Số đo ổn định, vì lượng bọt trong clip hầu như không đổi.

### Vật lạ

YOLO không ra hộp nào trong 240 khung. Clip cũng không có vật lạ.

## Đánh giá

| Hạng mục | Kết luận |
|---|---|
| Tràn | ✅ 1 sự kiện đúng, không báo sai, trễ dưới 1 s kể từ khi nước chạm vùng |
| Bọt | ✅ Hợp lý khi bể đã có bọt từ đầu (dùng cách đo theo màu) |
| Vật lạ | ✅ Không báo sai (chưa thử với vật thật) |

**Điểm cần biết:**
- **Báo sớm hơn được:** hiện vùng kiểm tra nằm trên nền, nên chỉ báo khi nước đã xuống tới đất. Có thể đặt thêm một vùng trên mặt ngoài thành bể để bắt dòng nước ngay khi tràn qua mép (khoảng 3,6 s). Việc này chưa thử.
- **Mỗi cách đo bọt có một điều kiện:** v3 cần nước sạch ở đầu clip; cách đo theo màu bị nhiễu bởi trời phản chiếu (clip 1). Khi triển khai, nên chọn theo tình trạng bể lúc khởi động, hoặc chụp sẵn một ảnh bể sạch.
- Clip do AI tạo, và mới thử 1 lần tràn. Cần thử thêm với tràn thật: nước loang chậm, nền ướt sẵn, có bóng người đi qua.
- Code thử nằm ở `scripts/run3.py` (thêm chế độ `foam_mode: colour`), chưa đưa vào `aiot/analyzers/`.

## File

| File | Nội dung |
|---|---|
| `phan_tich_tran_be.mp4` | Video phân tích. Khung vùng tràn chuyển vàng → đỏ khi đang tràn |
| `khung_tom_tat.jpg` | 10 khung, từ 0,7 s đến 9,9 s |
| `ket_qua.csv` | Số đo từng khung (`wall_changed` là tỷ lệ vùng tràn thay đổi) |
| `scripts/run3.py`, `cfg.json` | Script và cấu hình vùng |
