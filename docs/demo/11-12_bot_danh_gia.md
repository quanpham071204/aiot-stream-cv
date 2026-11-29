# Test bọt trên clip 11 và 12 (29/11/2026)

- **Clip:** `data/gemini/11_u_am.mp4` (prompt "trời âm u, bọt xám xanh") và `12_khong_bot.mp4` (prompt "không có bọt suốt clip"). Mỗi clip dài 10 s, 1280×720, 24 fps.
- **Code:** code trong repo (`Stabilizer`, `FoamCoverage` chạy cả 2 cách đo, YOLO `rac-noi_n640` ngưỡng 0,20, `ZoneIntrusionRule` có bộ lọc `foam_max`).
- **Cách chạy:** `docs/demo/5-10_vung/run_repo2.py` với vùng đo trong `docs/demo/11-12_vung/clip11.json` và `clip12.json`.

| Clip | Thực tế clip | `reference` | `colour` | Vật lạ |
|---|---|---|---|---|
| 11 | Đúng prompt. Bọt có **ngay từ đầu** (vòng sục, mảng bọt, vân bọt mảnh); góc trên phải có trời phản chiếu sáng | 0 → 4 % (bỏ qua bọt có sẵn) | 21–22 % suốt clip | 0 sự kiện |
| 12 | Đúng prompt: nước tối gợn sóng, lá vàng trôi, trời và cành cây phản chiếu | **0–0,2 %** (chỉ vài chiếc lá trôi) | **36–37 %, báo sai** | 0 sự kiện |

## Clip 11: số gần đúng nhưng do hai lỗi bù nhau

Lệnh: `python docs/demo/11-12_vung/tach_phan_chieu.py data/gemini/11_u_am.mp4 docs/demo/11-12_vung/clip11.json`

| Thời điểm | `colour` tổng | Phần trời phản chiếu | Phần còn lại |
|---|---|---|---|
| 0,5 s | 20,4 % | 8,6 % | 11,8 % |
| 4,5 s | 22,0 % | 8,7 % | 13,2 % |
| 8,5 s | 21,0 % | 9,2 % | 11,9 % |

- Khoảng **9 điểm** trong số đo của `colour` là trời phản chiếu, không phải bọt.
- Mắt ước lượng bọt thật khoảng 20 %. Vậy `colour` còn bỏ sót khoảng 8 điểm, chủ yếu là vân bọt mảnh màu xám xanh ở nửa trái.
- `reference` không dùng được vì bể không sạch lúc khởi động.

## Clip 12: xác nhận kết luận cũ

- `reference` gần như đúng hoàn toàn trên bể sạch, kể cả khi trời và cành cây phản chiếu chuyển động.
- `colour` báo sai 36 %, giống clip 5, 6 và 9 (42–47 %).

## Kết luận

- Trời phản chiếu là nguồn báo sai chính của `colour`, cả khi bể sạch lẫn khi bể có bọt.
- Hướng sửa vẫn như cũ: chụp sẵn một ảnh bể sạch từ camera (`calibrate: <ảnh>`) và luôn đo bằng `reference`.

**Giới hạn:** clip do AI tạo; 20 % bọt thật ở clip 11 là ước lượng của Claude bằng mắt, chưa phải nhãn chuẩn.

## File

| File | Nội dung |
|---|---|
| `11_u_am_phan_tich.mp4`, `12_khong_bot_phan_tich.mp4` | Video phân tích. Vùng hồng là bọt theo cách đo chính (clip 11: `colour`, clip 12: `reference`) |
| `11_u_am_khung.jpg`, `12_khong_bot_khung.jpg` | 10 khung mỗi clip |
| `11-12_vung/` | Vùng đo và script tách phần trời phản chiếu |
