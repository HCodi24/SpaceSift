# SpaceSift và MSCAD — đối chứng ảnh đơn

Ngày 28/12/2026 · Chưa đủ dữ liệu để kết luận hiệu quả. Đã xác minh SHA-256 của 20 ảnh kiểm tra và tạo 40 mã chấm, chưa chạy 40 phiên AI độc lập. Xem [kết quả từng ảnh](mscad-ab/results.md). Không tính ảnh phát triển hay các phản hồi mô phỏng vào kết quả A/B.

## Ca phát triển 14919

Ảnh JPEG 416 × 624 từ [The Met](https://www.metmuseum.org/art/collection/search/14919), CC0. Tôi xem ảnh và gọi SpaceSift 0.2.0 trước khi soạn chương trình thử MSCAD. Tôi đã có quyền xem dữ liệu danh mục và nhãn phát triển. Vì vậy ca này giúp kiểm tra chức năng và không phải phép chấm ẩn danh.

| Thao tác | Kết quả |
|---|---|
| [Phân tích ảnh](chair-dev/depth.png) | Depth Anything V2 Small lượng tử hóa, độ sâu nghịch đảo tương đối. |
| So sánh chân | Vùng A ở chân trước bên trái [0.388, 0.766, 0.419, 0.812], B ở chân sau bên trái [0.256, 0.732, 0.277, 0.766]. Trung vị 0.729 và 0.384, A gần hơn. Bố trí A về phía trước (−Y), B ở phía tựa lưng. |
| [Kiểm tra tựa lưng](chair-dev/back.png) | Vùng [0.13, 0.085, 0.63, 0.52] chứa nhiều lớp sâu. Theo đường viền RGB, giữ một tấm giữa thắt eo, hai khoảng hở và thanh đỉnh lượn. Không dùng trung vị cả vùng để suy ra độ dày. |
| Dựng và xem lại | [Lệnh đầu](chair-dev/program-before.json) tạo 17 chi tiết. [Bốn góc đầu](chair-dev/review-before.png) cho thấy khe sau mặt ghế. Một lượt sửa kéo đà sau tới dưới mặt, thêm nẹp mép sau và hạ đầu tấm giữa. [Lệnh sau sửa](chair-dev/program.json) tạo 18 chi tiết. |
| Kiểm tra hình học | Trình biên dịch MSCAD, OCCT, projections và verifyGeometry kiểm tra kích thước 500 × 452 × 940 mm. Đây là kích thước giả định. Góc khuất, kiểu mộng, tiết diện, màu gỗ và cách ghép mép sau chưa xác minh. |
| Mở và sửa | [Ghế mẫu](chair-dev/chair.mscad) mở lại được. Đổi T từ 28 lên 34 mm, dựng lại, lưu [bản sửa](chair-dev/chair-edit.mscad), mở và hoàn tác về dự án ban đầu. Thể tích riêng mặt chính đổi từ 5 515 735 lên 6 703 550 mm³. |

[Nhật ký ba lời gọi MCP](chair-dev/tools.json) lưu tọa độ, cảnh báo và phiên bản mô hình. [Ảnh bốn góc sau sửa](chair-dev/review.png) được kết xuất bằng CPU từ lưới OCCT theo bốn hướng của MSCAD, không phải ảnh chụp WebGL từ giao diện. Chưa xác minh vòng xem lại tự động với AI thật. Kiểm tra kích thước bao và mở lại chưa chứng minh độ bền, mối ghép hay dung sai sản xuất.

## Cách thực hiện đối chứng

1. Theo [quy tắc cố định](../eval/README.md), mỗi mã dùng một phiên sạch. Trình chạy dùng `mscad-ab/key.csv` để ghép mã với vật và nhánh. Chỉ gửi nội dung ảnh JPEG dưới tên trung tính và câu yêu cầu cố định. Không cung cấp kho mã, nhãn, số đo, đường dẫn hoặc mã danh mục cho AI. Nhánh B có thêm SpaceSift. Giữ cùng mô hình, phiên bản, mức suy luận, ngân sách, phiên bản MSCAD, một lượt sửa lỗi chương trình và một lượt xem lại bốn góc.
2. Lưu chương trình, bản dựng, ảnh xem lại và lỗi theo mã. Trong `mscad-ab/runs.csv`, ghi trạng thái `built` hoặc `build_error`, dấu nhận diện cấu hình chung (không gồm nhánh), số giây, số lần gọi SpaceSift, số lượt sửa lỗi và xem lại, kích thước bao XYZ theo mm. Nếu không nhận được phản hồi AI thì giữ `not_run` và ghi nguyên nhân riêng. Không đổi ca thiếu dữ liệu thành lỗi dựng.
3. Người chấm chỉ xem ảnh gốc, danh sách nhóm bộ phận, các cặp vùng rõ và bản dựng ẩn danh. Không đưa bảng khóa, nhật ký công cụ hay số lần gọi cho người chấm. Điền true/false trong `mscad-ab/grades.csv` cho đủ bộ phận, đúng thứ tự trước–sau, bịa chi tiết khuất. Khóa điểm rồi mới mở bảng kết quả.
4. Từ thư mục SpaceSift chạy `cargo run --release --locked --offline --example mscad_ab`. Lần đầu tạo bộ mã, các lần sau giữ nguyên mã và điểm. Chương trình đọc kết quả được ghi nhận, không gọi dịch vụ AI. Chỉ tính đạt nếu dựng được, đủ phần và đúng thứ tự. Báo riêng ước lượng sai tỷ lệ và phần khuất. B phải đạt thêm ít nhất 3/20 và không tăng lỗi dựng.

## Kệ 203842 · so sánh sơ bộ ngày 28/12/2026

Đã dừng lô theo yêu cầu để tiết kiệm token. Có 10 bản dựng (5 A, 5 B). Chỉ [ảnh 203842](../eval/images/203842.jpg) có đủ hai bản. Giữ lại A và chỉ chạy thêm B. Cả hai dùng GPT-6.2-Sol medium, sửa một lần do thiếu `plane.label`, xem lại bốn góc một lần, lưu và mở lại thành công.

| Chỉ số | [A · Không SpaceSift](mscad-ab/artifacts/0c263fe0-91f5-4085-99e6-5bb6bce0fbe6/final.png) | [B · Có SpaceSift](mscad-ab/artifacts/24b7fab7-6a65-4757-a7cc-990c8b50bb9d/final.png) |
|---|---:|---:|
| Rộng × sâu × cao (mm), mẫu 584 × 267 × 1.499 | 899,99 × 520 × 2.250 | 560 × 368 × 1.600 |
| Sai lệch rộng/cao | +2,67% | −10,16% |
| Sai lệch sâu/cao | +29,75% | +29,13% |
| Chi tiết | 97 | 75 |
| Thời gian ghi nhận (giây) | 339,8 | 399,4 |
| Token đầu vào (gồm phần lưu đệm) | 50.605 | 266.257 |
| Trong đó đã lưu đệm | 31.488 | 240.640 |
| Token đầu ra | 15.807 | 17.629 |
| Tổng đầu vào và đầu ra | 66.412 | 283.886 |
| Đầu vào chưa lưu đệm cộng đầu ra | 34.924 | 43.246 |

Hai bản đều thể hiện bốn chân, ba khoang, mái cong và lưới bên. B gần kích thước danh mục hơn trên cả ba trục nhưng trông hẹp hơn so với chiều cao. Cả hai đều quá sâu so với chiều cao. Đây là nhận xét khi đã biết nhánh nên chưa ghi điểm ẩn danh. Chưa có kết luận chung cho 20 ảnh.

Tổng hợp trường `usage` trong initial.json, repair.json và review.json của mỗi mã. B gọi SpaceSift 29 lần, trong đó 7 lần báo `decoder_busy`. Tổng token gấp 4,27 lần, phần chưa lưu đệm cộng đầu ra tăng 23,8%. Các số này không phải chi phí tiền và không bao gồm phần lô bị ngắt chưa trả về thống kê.
