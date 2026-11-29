# Test bọt trên 6 clip Gemini mới (29/11/2026)

- **Clip:** `Downloads/1.mp4` đến `6.mp4`, tạo bằng 6 prompt đầu. Mỗi clip dài 10 s, 1280×720, 24 fps.
- **Code:** dùng đúng code repo trên nhánh `quan/analyzers` (commit 508b068): `Stabilizer`, `FoamCoverage` (chạy cả 2 cách đo), YOLO `rac-noi_n640` ngưỡng 0,20 và `ZoneIntrusionRule` (vật nằm yên ≥ 1 s).
- **Vùng đo:** đa giác mặt nước vẽ trên khung đầu. Tứ giác là cả khung hình, nên % bọt tính theo diện tích trên ảnh (cùng cách ước lượng bằng mắt).
- **Script:** `scripts/run_repo.py`, `scripts/c1.json` đến `c6.json`.

| Clip | Prompt | Thực tế clip |
|---|---|---|
| 1 | Bọt lan dần từ nước sạch | Đúng: nước sạch 0–2,5 s, bọt trắng/kem trào từ ống bên trái và lan tới khoảng 1/3 mặt nước |
| 2 | Nắng thay đổi | Đúng: vài mảng bọt nhỏ đứng yên, nắng chói từ khoảng 4 s |
| 3 | Bọt xám cùng màu nước | Có vân bọt xám **ngay từ đầu** (không bắt đầu từ nước sạch); camera trôi 18 px |
| 4 | Bọt vàng nâu dày | Có mảng bọt **ngay từ đầu**, lan gần kín bể; camera zoom và trôi 21 px |
| 5 | Váng kem, nước đục | Thực tế ra **bể sục khí**: nước nâu sạch, rồi vòm sục, rồi lưới bọt kem. Không có cảnh váng mà không bọt như prompt |
| 6 | Camera rung | Camera **lia và zoom mạnh** (291 px). Đã có vòng sục ngay từ đầu |

## Kết quả bọt

Số trong ngoặc là % đo được tại 0,5 / 2,5 / 4,5 / 6,5 / 8,5 / 9,9 s. "Mắt" là ước lượng của Claude, chưa phải nhãn chuẩn. Lệnh tính: `python scripts/mae.py <thư mục này>`.

| Clip | Mắt | `reference` | `colour` | Cách nên dùng |
|---|---|---|---|---|
| 1 | 0, 1, 13, 24, 31, 33 | **MAE 2,5** (0, 1, 12, 21, 26, 27) | MAE 31,0 (46 → 52) | reference |
| 2 | khoảng 1 suốt clip | MAE 5,7 (0, 0, **15**, 8, 7, 7) | MAE 38,9 (43 → 36) | reference, nhưng báo sai khi nắng chói |
| 3 | 22 → 28 | MAE 22,8 (0 → 4) | **MAE 12,6** (43 → 36) | colour (bọt có từ đầu), nhưng vẫn đo dư |
| 4 | 20 → 80 | MAE 11,3 (0 → 71) | **MAE 2,8** (19 → 73) | colour |
| 5 | 0, 1, 15, 35, 43, 45 | **MAE 7,9** (0, 0, 10, 21, 31, 29) | MAE 22,5 (42 → 52) | reference |
| 6 | 12 → 47 | MAE 10,7 (0 → 41) | **MAE 8,8** (23 → 57) | colour |

**Khi chọn đúng cách đo:** sai số 2,5–12,6 điểm. Trung bình 6,1 điểm trên 5 clip, không tính clip 2 vì đó là clip thử nắng chói.

**Khi chọn sai cách đo, sai rất lớn:**
- `colour` trên bể nước sạch báo **42–47 %** ở cả 3 clip bắt đầu sạch (1, 2, 5), do trời phản chiếu khớp preset `grey`/`shadow`. Đây là lỗi đã thấy ở clip Gemini đầu tiên, và giờ lặp lại trên 3 clip khác.
- `reference` coi phần bọt có sẵn lúc khởi động là "nước sạch", nên bỏ qua phần bọt đó (clip 3, 4, 6).

**Điểm yếu riêng của từng cách:**
1. **`reference` đo thiếu bọt màu kem hoặc nâu nhạt trên nước nâu.** Clip 5 thiếu 10–16 điểm từ 6,5 s, chủ yếu ở nửa xa của bể; clip 1 thiếu khoảng 6 điểm ở cuối. Bọt kem chỉ sáng hơn nước vài chục mức, sát ngưỡng `ref_brighter` 30.
2. **Nắng chói (clip 2):** `reference` báo sai tới 15 % lúc nắng vừa lên, rồi khoảng 7 %; `colour` báo sai 35–46 %. Cần lấy mốc lại khi ánh sáng đổi hẳn.
3. **`colour` đo dư bọt xám (clip 3):** vùng nước sáng giữa các vân bọt bị tô kín thành một mảng (43 % so với mắt khoảng 22 %).

## Bám camera

- Clip 6 camera lia và zoom 291 px, không mất khung nào; đa giác vẫn nằm đúng trên mặt nước tới cuối clip. Clip 3 trôi 18 px, clip 4 trôi 21 px, đều bám được.
- Hạn chế: khi camera lia xa, phần mép ảnh lộ thêm thành bể nằm trong đa giác. Ở clip 6 cuối clip, dải thành bể bên phải bị tính là bọt, cộng thêm vài điểm %.

## Vật lạ (6 clip không có vật lạ thật)

| Clip | Sự kiện | Nguyên nhân |
|---|---|---|
| 1 | 3 sự kiện sai (1,3 s; 4,0 s; 4,4 s) | Ống xả nằm trong vùng mặt nước bị gọi là `floating_waste` (2 lần), và cụm bọt trào ra từ ống (1 lần) |
| 4 | 1 sự kiện sai (2,9 s) | Cụm bọt nâu sát thành trái |
| 2, 3, 5, 6 | 0 | Clip 5 có khoanh hộp vòm sục khí nhưng không nằm yên đủ 1 s |

Bộ lọc "lõi hộp là bọt" có trong script thử nhưng **chưa có trong repo**, nên vẫn báo nhầm cụm bọt. Ống xả cần được cắt ra khỏi đa giác vùng vật lạ.

## Kết luận

| Hạng mục | Kết luận |
|---|---|
| `reference`, bể sạch lúc khởi động | ✅ Dùng được (MAE 2,5 và 7,9). Đo thiếu bọt kem trên nước nâu |
| `colour`, bể đã có bọt | ⚠️ Dùng được với bọt trắng hoặc nâu dày (MAE 2,8 và 8,8); đo dư với bọt xám (12,6) |
| `colour`, bể sạch | ❌ Báo sai 42–47 %, không nên dùng |
| Nắng thay đổi | ⚠️ Cả 2 cách đều báo sai; `reference` sai ít hơn (7 % so với 35–46 %) |
| Bám camera | ✅ Chịu được lia và zoom 291 px |
| Vật lạ trên bọt | ❌ 4 sự kiện sai trên 2 clip |

**Đề xuất (chưa làm):**
1. **Không để cách đo phụ thuộc vào tình trạng bể lúc khởi động:** chụp sẵn **một ảnh bể sạch** từ chính camera (`calibrate: <ảnh>`) và luôn dùng `reference`. Với clip AI thì không làm được, vì không có ảnh sạch của cùng cảnh.
2. Đưa bộ lọc "lõi hộp là bọt" vào luật vùng vật lạ, chỉ áp dụng khi độ tin cậy dưới 0,5.
3. Thử hạ `ref_brighter` (ví dụ xuống 22) để bắt bọt kem, nhưng phải kiểm tra lại trên cả 10 clip để tránh khớp quá mức (overfit). Chưa thử.
4. Hỏi Mr. Khôi: lưới bọt kem mỏng trên nước nâu (clip 5) có tính là bọt không. Câu trả lời quyết định `reference` đang đo thiếu hay đang đo đúng.

**Giới hạn:** clip do AI tạo, và "mắt" là ước lượng của Claude. Clip 3–6 không đúng hẳn với prompt (xem bảng đầu).

## File

| File | Nội dung |
|---|---|
| `phan_tich_6_clip_bot.mp4` | 6 clip nối liền (60 s). Vùng tô hồng là bọt theo cách nên dùng; dòng trên cùng ghi % của cả 2 cách và độ lệch camera |
| `tong_quan_8.5s.jpg` | 6 clip tại 8,5 s |
| `khung_clip1.jpg` đến `khung_clip6.jpg` | 10 khung mỗi clip |
| `ket_qua_clip*.csv` | Số đo từng khung |
| `scripts/` | `run_repo.py`, `c1.json`…`c6.json`, `mae.py` |

## Sau khi thêm bộ lọc vật lạ trên bọt (cùng ngày)

**Đã đưa vào repo:**
- Vùng `foreign_object` có thêm 2 tùy chọn `foam_max: 0.4` và `foam_below_conf: 0.5`. Hộp nào có phần giữa (nửa trong) ≥ 40 % là bọt **và** độ tin cậy < 0,5 thì bị bỏ.
- Mặt nạ bọt lấy từ `foam_coverage` của cùng nguồn video. Pipeline giờ chạy analyzer trước luật vùng.
- Ở clip 1, ống xả được cắt ra khỏi đa giác vùng vật lạ (khai báo trong config, không phải code).
- **Test:** 5 test mới (`tests/test_foam_filter.py`), toàn bộ 175 test qua. 3 test clip cũng qua.

**Chạy lại 7 clip** gồm 6 clip bọt và clip vật lạ cũ (clip 7, `4_vat_la.mp4`). Mỗi clip chạy song song 2 luật, có và không có bộ lọc. Kết quả: `ket_qua_vat_la_sau_loc.txt`.

| Clip | Không lọc | Có lọc | Ghi chú |
|---|---|---|---|
| 1 | 1 sự kiện sai (cụm bọt trào từ ống, 4,0 s) | **1 sự kiện sai** (cùng cụm bọt, 4,5 s) | Hộp bị bỏ lúc độ tin cậy 0,26, rồi qua bộ lọc khi lên 0,56. 2 sự kiện ống xả trước đó đã hết nhờ cắt vùng |
| 2, 3, 5, 6 | 0 | 0 | |
| 4 | 1 sai (cụm bọt sát thành) | **0** | |
| 7 (vật lạ thật) | 5 sự kiện: chai nhãn xanh, túi đen ×3, găng xanh, tức 3 vật khác nhau | 3 sự kiện: túi đen ×2, găng xanh, tức **2 vật** | **Mất chai trong nhãn xanh**: chai nằm trong bọt, độ tin cậy 0,37, và cách đo theo màu tô cả chai trong suốt thành bọt |

**Tổng 6 clip không có vật lạ:** từ 4 sự kiện sai xuống còn 1 (cắt vùng bỏ được 2, bộ lọc bỏ được 1).

**Cái giá:** bộ lọc làm mất 1/3 vật thật bắt được ở clip 7 (chai trong). Túi đen vẫn bị báo 2 lần, vì chưa có bộ chống báo trùng.

**Nhận xét:**
- Không chỉnh ngưỡng theo kết quả này, để tránh khớp quá mức (overfit). Ví dụ nâng `foam_below_conf` lên 0,6 sẽ bỏ được ca còn lại ở clip 1, nhưng chỉ dựa trên 1 ca.
- Bộ lọc là tùy chọn của từng vùng. Muốn ưu tiên không bỏ sót vật trong suốt thì bỏ `foam_max` khỏi config.
- Cách bền hơn là Đạt fine-tune model trên khung hình bể, có cả mẫu âm (cụm bọt, vòm sục, ống xả). Khi đó không cần bộ lọc.

**File thêm:**
- `phan_tich_sau_loc_bot.mp4`: 7 clip; hộp xám là hộp bị lọc, kèm chữ "rejected: foam".
- `vat_la_sau_loc.jpg`: ảnh các sự kiện còn lại.
- `scripts/run_repo2.py`.
