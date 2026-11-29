# Demo CV trên clip bể sục khí (Gemini, 29/11/2026)

Clip: `Downloads/gemini_generated_video_cf1ab3f2.mp4`. Video do Gemini tạo, dài 10 s, 1280×720, quay từ lan can.
Diễn biến clip:
- 0–1 s: nước nâu phẳng lặng.
- 1–2 s: vài chỗ trào bọt.
- 2–5 s: các vòng sục khí nổi bọt trắng.
- Từ khoảng 6 s: cả bể bị khuấy đục, có dải váng màu kem và vệt bọt trắng.

## Cách chạy (bản v3)

- **Vùng nước:** vẽ bằng đa giác 14 điểm sát mép bể, không còn là tứ giác. Logo Gemini góc dưới phải được loại khỏi vùng. Một tứ giác riêng dùng để quy đổi phối cảnh sang góc nhìn từ trên xuống.
- **Bám camera:** khớp điểm đặc trưng trên lan can, thành bể và ống với khung đầu. Ở clip này camera gần như đứng yên, lệch tối đa 3 px.
- **Bọt:** so từng điểm ảnh với chính nó lúc nước sạch (10 khung đầu). Bản v3 thay quy tắc của v2. Một điểm được tính là bọt nếu:
  - sáng hơn lúc sạch ít nhất **30** mức; **hoặc**
  - vừa đậm màu hơn ít nhất 30 mức, vừa sáng hơn ít nhất **20** mức.
- **Tràn:** dùng analyzer `Overflow` của repo, đặt vùng kiểm tra trên mặt thành bể bên phải và chạy trên khung đã khử rung.
- **Vật lạ:** YOLO `rac-noi_n640` qua 3 bộ lọc: tâm hộp phải nằm trong vùng nước; lõi hộp không được là bọt; vật phải nằm yên ≥ 1 s.

**Vì sao đổi ngưỡng so với v2:** khi nước bị khuấy, nó đậm màu hơn nhiều (độ bão hòa tăng từ 20 lên khoảng 85) nhưng chỉ sáng hơn khoảng 15 mức. Ngưỡng của v2 (sáng hơn 15, hoặc đậm màu hơn 30) vì thế tính cả nước đục là bọt và báo tới 86 %. Bọt thật thì sáng hơn 49–109 mức. Bộ ngưỡng mới được chọn sao cho đúng trên **cả hai** clip Gemini.

## Kết quả

| Thời điểm | 0,7 s | 1,8 s | 2,7 s | 3,6 s | 4,5 s | 5,4 s | 6,3 s | 7,2 s | 8,1 s | 9,9 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Mắt (Claude ước lượng) | 0 | 2 | 6 | 10 | 14 | 20 | 30 | 45 | 48 | 50 |
| Ngưỡng cũ (v2) | 0,1 | 2 | 9 | 13 | 17 | 27 | 71 | 84 | 85 | 86 |
| **v3** | **0** | 1 | 4 | 8 | 9 | 14 | 43 | 65 | 65 | 66 |

- **Đến 5,4 s:** bám sát mắt, sai số trung bình 2,8 điểm.
- **Từ 6,3 s:** v3 cao hơn mắt khoảng 15–17 điểm. Chênh lệch nằm ở **dải váng màu kem** phía xa và bên phải. v3 tính dải này là bọt, còn ước lượng bằng mắt chỉ tính một phần. Dải này nhìn bằng mắt cũng khó nói là bọt hay nước đục, nên cần người có chuyên môn (Mr. Khôi) xác nhận.
- **Tràn:** 0 sự kiện. Vùng thành bể thay đổi tối đa 8 %, dưới ngưỡng báo 15 %. Clip không có tràn thật, nên kết quả đúng.
- **Vật lạ:** YOLO không ra hộp nào trong cả 240 khung, và clip cũng không có vật lạ. Các chỗ trào bọt lúc 1,8 s và 3,6 s không bị gọi là vật lạ.

## Clip 1 (bọt nâu) chạy lại bằng v3

Kết quả nằm ở `gemini/v3/`.

| | Nước sạch | Sai số trung bình | Tràn | Vật lạ |
|---|---|---|---|---|
| v2 | 0,4 % | 4,6 | 1 sự kiện đúng (4,0 s) | 0 |
| v3 | 0 % | 6,8 | 1 sự kiện đúng (4,0 s) | 0 |

v3 kém v2 khoảng 2 điểm trên clip 1, vì bỏ sót vài vệt bọt trắng mỏng nằm trên vùng phản chiếu. Đổi lại, v3 không còn báo nhầm nước đục là bọt như v2 trên clip 2.

## Đánh giá cuối

| Hạng mục | Clip 2 | Ghi chú |
|---|---|---|
| Bọt | ✅ Đúng giai đoạn đầu và xu hướng | Cần chốt "váng kem có tính là bọt không" |
| Tràn | ✅ Không báo sai | Clip không có tràn thật |
| Vật lạ | ✅ Không báo sai | Clip không có vật lạ thật, nên chưa đo được khả năng bắt |

**Giới hạn:**
- Cả hai clip đều do AI tạo. Ngưỡng được chọn trên chính 2 clip này, và sai số được đo so với ước lượng bằng mắt của Claude, chưa có nhãn chuẩn. Cần thử lại trên clip quay thật.
- Phương pháp cần nước sạch trong 10 khung đầu và ánh sáng ổn định.
- Các thay đổi mới nằm trong `scripts/run3.py`, chưa đưa vào `aiot/analyzers/` và chưa có test.

## File

| File | Nội dung |
|---|---|
| `phan_tich_be_suc_khi.mp4` | Video phân tích clip 2 |
| `khung_tom_tat.jpg` | 10 khung đại diện |
| `ket_qua.csv` | Số đo từng khung, kèm độ lệch camera |
| `scripts/run3.py`, `cfg.json` | Script và cấu hình vùng của clip 2 (`cfg1.json` cho clip 1) |
| `scripts/tune.py` | Dò ngưỡng trên cả hai clip |
