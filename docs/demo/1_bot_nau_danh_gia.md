# Đánh giá CV trên clip Gemini (29/11/2026), bản v2

Clip: `Downloads/gemini_generated_video_947c93ba.mp4`. Video do Gemini tạo, dài 10 s, 1280×720, 24 fps.
Diễn biến: nước sạch (0–1 s), sục khí làm bọt trắng nổi thành vòng (1–4 s), bọt nâu tràn vào và bò lên thành bể (từ khoảng 4 s), phủ phần lớn mặt nước (4–10 s).

## Sửa theo góp ý của Quân

| Góp ý | Nguyên nhân | Cách sửa (v2) |
|---|---|---|
| 1. Nước chưa có bọt nhưng bị tô gần hết (36 %) | Trời phản chiếu làm nước xám sáng, khớp preset `grey`/`shadow` và vượt mức hiệu chỉnh chung | So **từng điểm ảnh** với chính nó lúc nước sạch (giá trị lớn nhất trong 10 khung đầu). Chỉ tính là bọt nếu điểm đó sáng hơn ít nhất 15 mức, hoặc đậm màu hơn ít nhất 30 mức |
| 2. Chỗ sục khí bị gọi là vật lạ | Model rác nổi chưa từng thấy bể thật, nên gọi cụm bọt sục là `floating_waste`. Ngoài ra logo watermark cũng bị gọi là vật lạ | Bỏ hộp có tâm nằm ngoài mặt nước (loại logo). Bỏ hộp có lõi giữa ≥ 40 % là bọt. Chỉ báo sự kiện khi cùng một vật nằm trên mặt nước ≥ 1 s |
| 3. Biên ROI không sát mặt nước | Biên vẽ cố định, lùi vào trong khoảng 80 px, trong khi camera trôi (xuống khoảng 50 px, xoay 1,8°) | Vẽ lại biên sát mép thành bể. **Bám theo camera**: khớp điểm đặc trưng trên thành bể (đã che logo) với khung đầu. Vùng tràn được xét trên khung đã khử rung |

## Kết quả v1 → v2

### Bọt (% mặt nước)

"Mắt" là ước lượng bằng mắt của Claude, không phải nhãn chuẩn.

| Thời điểm | 0,7 s | 2 s | 3 s | 4 s | 5 s | 6 s | 8 s | 9,9 s | Sai số trung bình (MAE) |
|---|---|---|---|---|---|---|---|---|---|
| Mắt | 0 | 8 | 18 | 40 | 55 | 62 | 68 | 70 | |
| v1 (foam.py mặc định) | **36** | 38 | 29 | 39 | 46 | 64 | 72 | 74 | 12,0 |
| v2 | **0,4** | 9 | 22 | 38 | 44 | 56 | 62 | 64 | **4,6** |

v2 hết báo sai lúc nước sạch, và bám đúng từng giai đoạn. Bọt dày cuối clip thiếu khoảng 6 điểm, do vài vệt bọt trắng mỏng nằm trên vùng phản chiếu chưa được tính.

### Tràn (vùng đỉnh thành bể)

| | v1 | v2 |
|---|---|---|
| Số sự kiện | 2 (1,1 s và 6,1 s) | 1 (4,0 s) |
| Đúng/sai | Cả 2 sai, do camera trôi | **Đúng**: bọt nâu bò qua thành bể lúc 3,9–4,5 s (xem `tran_thanh_be.jpg`) |

### Vật lạ

| | v1 | v2 |
|---|---|---|
| Khung có hộp | 145/240, tất cả sai (logo, cụm bọt sục) | 0/240 hộp được giữ (145 khung có hộp thô, đều bị lọc) |
| Sự kiện | không đếm | 0 |

Clip không có vật lạ thật. Vì vậy v2 chỉ chứng minh đã **hết báo sai**, chưa chứng minh **bắt được** vật lạ thật.

## Đánh giá cuối

| Hạng mục | Kết luận |
|---|---|
| Bọt | ✅ Dùng được để demo. MAE 4,6 điểm trên clip này |
| Tràn | ✅ Bắt đúng 1 lần tràn, không còn báo sai do camera trôi |
| Vật lạ | ⚠️ Hết báo sai, nhưng chưa thử với vật thật |

**Giới hạn (cần nói rõ khi báo cáo):**
- Clip do AI tạo, chỉ dài 10 s. Các ngưỡng (15/30/40 %) được chọn trên **chính clip này**, nên có thể khớp quá mức (overfit). Cần thử lại trên clip thật.
- Cách so từng điểm ảnh cần **nước sạch trong 10 khung đầu** và ánh sáng ổn định. Nếu nắng thay đổi giữa chừng, cần lấy lại mốc.
- Lọc "lõi hộp là bọt" sẽ bỏ sót vật **màu trắng giống bọt** (ví dụ hộp xốp trắng). Bám camera cần thành bể có vân để khớp điểm.
- **Các sửa đổi này mới nằm trong script thử nghiệm** (`scripts/`), chưa đưa vào `aiot/analyzers/` của repo, chưa có test.

## File

| File | Nội dung |
|---|---|
| `phan_tich_bot_gemini_v2.mp4` | Video v2. Vùng tô hồng là bọt, viền xanh là ROI bám camera, khung vàng/đỏ là vùng tràn, hộp xám là hộp bị loại kèm lý do |
| `khung_tom_tat_v2.jpg` | 10 khung đại diện |
| `tran_thanh_be.jpg` | Vùng tràn đã khử rung, ở 0,5 / 3 / 3,9 / 4,5 / 5 / 7 s |
| `ket_qua_v2.csv` | Số đo từng khung |
| `phan_tich_bot_gemini.mp4`, `khung_tom_tat.jpg`, `ket_qua.csv` | Bản v1, giữ lại để so sánh |
| `scripts/track2.py`, `run2.py`, `refpix.py` | Script bám camera, chạy v2, dò ngưỡng |
