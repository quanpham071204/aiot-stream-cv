# Clip test Gemini (bọt, tràn, vật lạ)

Từ 29/11/2026, nhóm chỉ test và demo CV trên video quay sẵn, không dùng webcam thật. 4 clip dưới đây do Gemini tạo, mỗi clip dài 10 s, độ phân giải 1280×720.

| File | Cảnh | Dùng để thử |
|---|---|---|
| `1_bot_nau.mp4` | Nước sạch (0–1 s), sục khí nổi vòng bọt trắng, bọt nâu tràn vào và bò lên thành bể (khoảng 4 s). Camera trôi khoảng 53 px | Bọt `reference`, tràn trên đỉnh thành, khử rung |
| `2_be_suc_khi.mp4` | Bể sục khí: nước nâu phẳng lặng, rồi vòng bọt trắng, rồi cả bể bị khuấy đục, có váng kem (từ khoảng 6 s) | Bọt `reference` khi nước đục |
| `3_tran_be.mp4` | Bể đầy bọt ngay từ đầu. Nước tràn qua mép (khoảng 3,6 s) xuống nền (4,2–4,5 s) | Tràn, bọt `colour` |
| `4_vat_la.mp4` | Ống xả đổ khoảng 10 vật vào bể có bọt (chai, cốc trong, túi đen, nắp vàng, găng xanh...) trong khoảng 1,8–8 s | Vật lạ |

## Chạy

```
python run.py --config config.demo.gemini.yaml --duration 15
```

- Vùng đo của từng clip nằm trong `config.demo.gemini.yaml`: tứ giác phối cảnh, đa giác mặt nước, ô loại logo và đồng hồ, vùng tràn, vùng vật lạ.
- Model vật lạ `models/rac-noi/rac-noi_n640.pt` không có trong git, cần xin Đạt.
- Kết quả được ghi vào `output/demo_gemini/`, gồm `events.jsonl`, ảnh và clip bằng chứng.

## Kết quả

Kết quả đo bằng code trong repo (`aiot/analyzers`, `aiot/stabilize.py`):

| Clip | Bọt | Tràn | Vật lạ |
|---|---|---|---|
| 1 | `reference`: nước sạch đo 0 % (cách đo theo màu báo 36 %), sai số trung bình 6,8 điểm so với mắt | 1 sự kiện đúng, lúc 3,96 s | 0 báo sai |
| 2 | `reference`: sai số 2,8 điểm đến 5,4 s, sau đó cao hơn mắt khoảng 16 điểm (dải váng kem) | 0 | 0 |
| 3 | `colour`: 51–57 % (mắt khoảng 55 %) | 1 sự kiện đúng, lúc 4,71 s | 0 |
| 4 | `colour`: 31–36 % | 0 | Bắt 3/10 vật (chai nhãn xanh, túi đen, găng xanh), 0 báo sai. Túi đen bị báo 2 lần |

- Chạy toàn luồng `run.py` với cả 4 clip cùng lúc (29/11): tràn ở clip 1 và 3, 4 sự kiện `foreign_object` ở clip 4, không có sự kiện nào khác. Ảnh: `docs/demo/run_py_su_kien.jpg`.
- So với script thử, % bọt lệch trung bình 0,07–0,72 điểm tại 10 thời điểm mỗi clip, và các sự kiện tràn giống hệt.
- Video phân tích và bản đánh giá từng clip nằm trong `docs/demo/`. Các bản đánh giá viết lúc còn dùng script thử, nên còn nhắc tới `scripts/`.

**Giới hạn:**
- Clip do AI tạo. "Mắt" là ước lượng của Claude, chưa phải nhãn chuẩn.
- Ngưỡng `reference` được chọn trên chính clip 1 và 2. Cần thử lại trên video bể thật.

## Clip 5–12: test bọt (29/11/2026)

8 clip tạo thêm bằng prompt thử bọt. Mỗi clip dài 10 s, 1280×720, 24 fps. Trong `docs/demo/5-10_bot_danh_gia.md`, clip 5–10 được đánh số 1–6 theo thứ tự.

| File | Cảnh | Cách đo nên dùng | MAE so với mắt |
|---|---|---|---|
| `5_bot_lan_tu_nuoc_sach.mp4` | Nước sạch, rồi bọt trắng/kem trào từ ống lan ra khoảng 1/3 mặt nước | `reference` | 2,5 |
| `6_nang_choi.mp4` | Vài mảng bọt nhỏ đứng yên, nắng chói từ khoảng 4 s | `reference` | 5,7 (báo sai 7–15 % khi chói) |
| `7_bot_xam.mp4` | Vân bọt xám có sẵn từ đầu | `colour` | 12,6 (đo dư) |
| `8_bot_vang_day.mp4` | Bọt vàng nâu dày lan gần kín bể; camera zoom nhẹ | `colour` | 2,8 |
| `9_suc_khi_bot_kem.mp4` | Nước nâu sạch, rồi vòm sục khí, rồi lưới bọt kem | `reference` | 7,9 (đo thiếu bọt kem) |
| `10_camera_lia.mp4` | Vòng sục khí; camera lia và zoom 291 px | `colour` | 8,8 |
| `11_u_am.mp4` | Trời âm u, bọt xám xanh có sẵn từ đầu, trời phản chiếu ở góc trên phải | `colour` | Tổng gần đúng (21 % so với mắt khoảng 20 %), nhưng 9 điểm là trời phản chiếu |
| `12_khong_bot.mp4` | Không có bọt: gợn sóng, lá trôi, trời và cành cây phản chiếu | `reference` | `reference` 0–0,2 %; `colour` báo sai 36 % |

- `colour` trên bể sạch (clip 5, 6, 9, 12) báo sai 36–47 %, chủ yếu do trời phản chiếu. `reference` bỏ qua phần bọt có sẵn lúc khởi động.
- Vật lạ (6 clip không có vật lạ thật):
  - Không có bộ lọc trên bọt: 4 sự kiện sai.
  - Sau khi cắt ống xả ra khỏi vùng và thêm `foam_max`: còn 1 sự kiện sai.
  - Đổi lại, ở clip 4 bộ lọc làm mất chai trong suốt.
- Vùng đo của từng clip nằm trong `docs/demo/5-10_vung/clipN.json`: `poly` là mặt nước, `zone` là vùng vật lạ (nếu khác `poly`), `exclude` là các ô loại. Chạy lại bằng `docs/demo/5-10_vung/run_repo2.py`.
- Video phân tích: `docs/demo/5-10_bot_phan_tich.mp4`. Đây là clip 5–10, nối tiếp là clip 4 để kiểm tra bộ lọc vật lạ.
- Clip 11 và 12: bản đánh giá `docs/demo/11-12_bot_danh_gia.md`, vùng đo `docs/demo/11-12_vung/`, video `docs/demo/11_u_am_phan_tich.mp4` và `12_khong_bot_phan_tich.mp4`. Không có sự kiện vật lạ nào.
