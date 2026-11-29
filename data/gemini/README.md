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
