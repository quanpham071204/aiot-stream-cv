# Test vật lạ trên clip Gemini (29/11/2026)

**Clip:** `Downloads/gemini_generated_video_9d9986d4.mp4`
- Video do Gemini tạo, dài 10 s, 1280×720.
- Cảnh camera giám sát (lớp phủ chữ "CAM-08"): ống xả đổ nước vào bể có bọt.
- Rác trôi ra theo dòng xả trong khoảng 1,8–8 s.

## Vật lạ có trong clip (đếm bằng mắt, khoảng 10 vật)

| # | Vật | Xuất hiện trên mặt nước |
|---|---|---|
| 1 | Chai nước nhựa trong, nhãn xanh | khoảng 2,5 s |
| 2–3 | 2 cốc nhựa trong | khoảng 2,7 s và 3,6 s |
| 4 | Cụm lá, rác vụn | khoảng 2,7 s |
| 5 | Túi/màng nhựa trong | khoảng 4 s |
| 6 | Túi ni lông đen | khoảng 5 s |
| 7 | Chai nhựa vàng | khoảng 5,4 s |
| 8 | Nắp chai vàng | khoảng 5,4 s |
| 9 | Vật dài màu đen (bút/ống) | khoảng 5,4 s |
| 10 | Găng tay/giẻ xanh | khoảng 7,5 s |

## Kết quả

### Sự kiện vật lạ (model `rac-noi_n640`, ngưỡng 0,20)

| Sự kiện | Lúc | Vật |
|---|---|---|
| 1 | 5,88 s | Túi ni lông đen (#6) |
| 2 | 9,00 s | Găng tay xanh (#10) |

- **Bắt đúng 2/10 vật (20 %). Báo sai 0.**
- Nhiều vật khác (chai vàng, nắp vàng, vật đen) có lúc được khoanh hộp, nhưng không nằm yên đủ 1 s trên một vị trí, hoặc bị gộp chung với túi đen ngay cạnh.
- Chai nhãn xanh (#1) được khoanh hộp lúc 2,7 s, nhưng sau đó trôi vào mảng bọt và bị bộ lọc "lõi hộp là bọt" loại.

### So sánh model và ngưỡng (đếm vật nằm trên mặt nước ≥ 1 s, chưa lọc bọt)

| Model / ngưỡng | Vật khác nhau bắt được | Báo sai |
|---|---|---|
| rac-noi n640, ngưỡng 0,35 (mặc định) | 2: túi đen, găng xanh | 0 |
| rac-noi n640, ngưỡng 0,20 | 3: chai xanh, túi đen (bị đếm 5 lần do mất dấu), găng xanh | 0 |
| rac-noi n1280, ngưỡng 0,20 | 3: túi đen, nắp vàng, găng xanh | 0 |
| YOLO COCO gốc (lớp bottle, cup...), ngưỡng 0,25 | 0 | 0 |

Ảnh cắt từng vật: `so_sanh_model.jpg`. Model **chưa bao giờ báo nhầm**, nhưng **bỏ sót nhiều**. Các vật trong suốt (cốc, chai trong, màng nhựa) hầu như không được bắt.

### Bọt và tràn

- **Bọt:** 31–36 %, tăng nhẹ khi dòng xả khuấy bọt. Cách đo theo màu (4 màu) tô đúng các vệt trắng và cụm bọt nâu.
- **Tràn:** 0 sự kiện (vùng kiểm tra trên thành trái thay đổi 0 %). Clip không có tràn, nên kết quả đúng.

## Lỗi phát hiện khi chạy

1. **`foam.py`, hàm `_order_corners`** chọn góc "trên trái" theo tổng x+y nhỏ nhất.
   - Với tứ giác phối cảnh có một góc nằm ngoài khung ảnh (ở đây là −394, 700), hàm chọn nhầm góc, nên ảnh nắn bị xoay 90°.
   - % bọt gần như không đổi, vì vẫn cùng tập điểm ảnh. Nhưng ảnh nắn bị méo, và bộ lọc cục bộ tính theo cửa sổ khác.
   - Trong `pick_roi.py`, các góc được chọn bằng chuột nên luôn nằm trong ảnh. Lỗi chỉ gặp khi tự gõ tứ giác ra ngoài khung. **Mức độ: nhẹ.**
2. **Lỗi ở script thử, không phải ở repo:** script thử gọi YOLO tracking mà không truyền `tracker="bytetrack.yaml"`, nên YOLO dùng mặc định BoT-SORT và không gán ID nào. Đã thay bằng bộ bám IoU đơn giản (`scripts/ioutrack.py`) và thêm chống báo trùng (cùng chỗ trong 5 s chỉ báo 1 lần). `aiot/vision.py` của repo có truyền `bytetrack.yaml`: kiểm tra trên clip này thấy có ID ở cả 111/111 khung có hộp.

## Đánh giá

| Hạng mục | Kết luận |
|---|---|
| Vật lạ: báo sai | ✅ 0 trên cả 4 cấu hình |
| Vật lạ: độ nhạy | ❌ Chỉ 2–3/10 vật. Model train trên ảnh sông (mAP50 0,42) chưa nhận được chai, cốc trong trên nền bọt |
| Bọt | ✅ Hợp lý |
| Tràn | ✅ Không báo sai |

**Cần làm để vật lạ dùng được cho demo:**
1. Đạt fine-tune trên khung hình bể (`train.py --step 3`), có nhiều chai, cốc trong, túi, nắp. Clip Gemini này có thể cắt khung để gán nhãn thử.
2. Bộ lọc "lõi hộp là bọt" loại nhầm vật trong hoặc trắng nằm trong bọt (chai #1). Nên chỉ dùng bộ lọc này khi độ tin cậy thấp, ví dụ dưới 0,5.
3. Ghép các track gần nhau để không đếm một vật nhiều lần.

**Giới hạn:** clip do AI tạo, danh sách 10 vật do Claude đếm bằng mắt, và chỉ có 1 clip.

## File

| File | Nội dung |
|---|---|
| `phan_tich_vat_la.mp4` | Video phân tích. Hộp xanh lá là vật được giữ (kèm số giây nằm yên); hộp xám là hộp bị loại, kèm lý do |
| `khung_tom_tat.jpg` | 10 khung đại diện |
| `su_kien_vat_la.jpg` | Ảnh 2 sự kiện vật lạ |
| `so_sanh_model.jpg` | Ảnh cắt vật mỗi model bắt được |
| `scripts/` | `run3.py`, `ioutrack.py`, `models.py`, `cfg.json` |
