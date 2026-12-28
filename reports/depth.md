# SpaceSift 0.2.0 — Đo chiều sâu tương đối trên CPU

## Cấu hình chốt trước khi chấm tập kiểm tra

Ngày 28/12/2026, Windows, Rust 1.94.1, ort và ort-sys 2.0.0-rc.12, CPU với 4 luồng nội toán tử. [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx), model_quantized.onnx, 27.258.801 byte. SHA-256 của trọng số là `fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d`.

- Mã tính vùng SHA-256 `F764BC574FFA099BCE384215BA4595A3E99F293B71EB881A8FFFA511F449C470`.
- Mã suy luận SHA-256 `865138AB95E7C29B45A8BF847EC06626C5C5422FF32486D00016A4AF88004E8E`.
- Tệp chạy đã đo SHA-256 `F2AE6C5A02CF75DA5856B5E6012BE04899EC3A63AD58725DD85DF92F9E9554CF`.

Sau xoay EXIF, lấy tỉ lệ gần 1 nhất để một cạnh đạt 518, giới hạn cạnh dài 896 rồi làm tròn theo bội số 14. Không đệm. Resize Catmull-Rom, RGB chia 255, chuẩn hóa NCHW với trung bình [0.485,0.456,0.406] và độ lệch chuẩn [0.229,0.224,0.225]. Chuẩn hóa đầu ra min–max riêng từng ảnh, nội suy tuyến tính về kích thước gốc. Giá trị lớn hơn tương ứng gần camera hơn. Không so sánh độ sâu qua hai ảnh khác nhau.

Mỗi ảnh dùng một tiến trình mới. Mỗi cặp lấy hai vùng 5 × 5 theo [quy tắc đã lập](../eval/README.md), kiểm tra thêm thứ tự đảo. Không gửi nhãn cho máy chủ. Từ chối kết luận nếu hai hộp chồng nhau, dưới 5 mẫu hoặc dưới một nửa số mẫu hợp lệ, khoảng tứ phân vị (IQR) lớn hơn 0,28, hoặc chênh lệch trung vị không vượt quá giá trị lớn hơn giữa ngưỡng tối thiểu và trung bình hai IQR. Cảnh báo lẫn nền khi IQR vượt 0,12.

## Hiệu chỉnh trên 10 ảnh phát triển

| Ngưỡng | Đúng trên số đã trả lời | Trả lời trên số cặp rõ | Kết luận trên cặp mơ hồ |
|---|---|---|---|
| 0,018 | 58/59 | 59/60 | 4/10 |
| 0,045 | 56/57 | 57/60 | 1/10 |

Chọn 0,045 trước khi mở tập kiểm tra vì giảm 3 lần kết luận trên cặp mơ hồ, đổi lại bỏ qua thêm 2 cặp rõ. Dữ liệu lần cuối ở [depth-dev.json](depth-dev.json). Không chỉnh cấu hình theo 20 ảnh kiểm tra.

## Kết quả trên 20 ảnh kiểm tra

[Chi tiết 140 cặp](depth-test.json) · [Kết quả MCP mẫu](depth-example.json) · [Ảnh chiều sâu](depth-preview.png) · [Ảnh cắt](depth-crop.png)

| Chỉ số | Kết quả | Mục tiêu |
|---|---:|---:|
| Chính xác trên các cặp rõ đã trả lời | 112/112 (100%) | ≥ 85% |
| Tỷ lệ trả lời trên các cặp rõ | 112/120 (93,33%) | ≥ 80% |
| Trả unknown trên cặp mơ hồ | 19/20 (95%) | Theo dõi riêng |

- Tám cặp rõ nhận `unknown`. Sáu cặp chênh lệch chưa đủ lớn nằm ở ảnh 15389, 186620, 211382 và 203842. Hai cặp ở ảnh 203809 có nhiều lớp sâu trong vùng.
- Ảnh 14297, cặp r3–r2 được gán nhãn mơ hồ nhưng mô hình kết luận r2 gần hơn. Chênh lệch trung vị khoảng 0,078 vượt ngưỡng. Giữ lại trường hợp này, không chỉnh ngưỡng từ dữ liệu kiểm tra.
- Đảo A và B cho từng cặp giữ đúng tính đối xứng. Mỗi lần gọi phân tích lần hai đều trả cùng mã phiên từ bộ nhớ đệm.
- Các cặp chia sẻ vùng trên cùng vật thể. Đây là nhãn quan sát do trợ lý gán trên ảnh nội thất bảo tàng, chưa có người thứ hai hoặc thiết bị đo xác nhận. 100% chỉ là mức khớp nhãn trên 112 cặp đã trả lời trong tập này. Các vùng đã được chỉ định trước. Chưa kiểm tra khả năng AI tự tìm bộ phận hay dựng CAD.

## Hiệu năng và kiểm thử

| Chỉ số trên 20 tiến trình mới | Trung vị | Nhỏ nhất – lớn nhất |
|---|---:|---:|
| Khởi động, cấp ảnh và bắt tay MCP | 22,90 ms | 17,83 – 29,38 ms |
| Phân tích lần đầu gồm tải mô hình và trả PNG | 2.235,34 ms | 1.355,62 – 2.804,52 ms |
| Gọi lại cùng ảnh, không yêu cầu PNG | 0,482 ms | 0,366 – 0,733 ms |
| Bộ nhớ đỉnh tiến trình theo Windows | 312,39 MiB | 188,23 – 360,18 MiB |

Bộ nhớ là PeakWorkingSetSize của máy chủ. Đỉnh lớn nhất trên cả hai tập là 364,84 MiB. Đây là chi phí của từng ảnh trong bộ thử, không phải giới hạn bộ nhớ tối đa cho mọi tệp đầu vào.

Chạy `target\release\examples\evaluate.exe smoke` trong môi trường CodexSandboxOffline với trọng số đã lưu. Gửi yêu cầu phân tích, hủy qua MCP sau 40 ms, gọi lại và xác nhận có kết quả mới rồi nhận kết quả từ bộ nhớ đệm. Bài thử kiểm tra hủy từ phía khách và khả năng phục hồi, không đo riêng thời gian dừng của từng toán tử. Đã kiểm tra thêm đường dẫn mô hình thiếu, trọng số hỏng, EXIF, hộp sát biên, ảnh dọc và ngang, vùng mỏng hoặc chồng lấn, dữ liệu trộn nền, thứ tự đảo và độ sâu gần bằng nhau.

Để tái lập, làm theo [README](../README.md) từ thư mục SpaceSift. Cần tải trước các thư viện build và trọng số. Khi chấm tiếp, giữ tập kiểm tra tách khỏi tập hiệu chỉnh.
