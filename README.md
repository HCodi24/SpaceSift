# SpaceSift

Máy chủ MCP viết bằng Rust, chạy cục bộ qua stdio. Bản 0.2.0 giải mã JPEG, PNG và WebP, áp dụng hướng EXIF, chuyển sang RGB8 và ước lượng chiều sâu tương đối trên CPU. AI có thể xem vùng và so sánh thứ tự gần–xa trong cùng một ảnh. Kết quả không cho biết kích thước thật hoặc hình dạng mặt khuất.

## Thử nghiệm đa góc

`reconstruct_views` nhận `image_ids` gồm 3–5 ID đã cấp quyền của cùng vật thể. Phải dùng bản vừa biên dịch. Các chức năng từng ảnh vẫn chạy độc lập. Chỉ tính năng đa góc dùng thêm Python với OpenCV và NumPy, đã thử phần xử lý bằng Python 3.13.3, OpenCV 4.12.0 và NumPy 2.2.6.

Trong PowerShell tại thư mục SpaceSift, khi môi trường Python đã có hai thư viện, chạy trước khi mở tiến trình chủ.

```powershell
$env:SPACESIFT_PYTHON = (Get-Command python).Source
python -I -c "import cv2,numpy"
python -B src/test_spacesift_views.py
cargo test --locked --offline five_images_and_no_ungranted_view
```

Nếu thiếu biến môi trường, công cụ trả `multiview_disabled`. Rust chỉ truyền khung xám đã kiểm tra và xoay theo EXIF sang tiến trình con qua stdin. Hủy hoặc quá 25 giây sẽ dừng tiến trình con. Kết quả `insufficient` nghĩa là không đủ bằng chứng. Với `sparse`, mỗi mẫu chứa XYZ tương đối và danh sách chỉ số ảnh từ 0. Ba lưới chiếu biểu thị vùng có điểm, không phải đường bao hay kích thước. Tiêu cự giả định bằng cạnh dài đã chuẩn hóa 1600 px. Nền và vật thể lặp có thể gây ghép nhầm. Không dùng cho đo sản xuất.

Khi ghép góc, Rust chuyển RGB đã xoay theo EXIF, giới hạn cạnh dài 1600 pixel. Với vật thể có màu chủ đạo ở giữa ảnh, worker lọc nền và dải dài có vạch trước khi tìm điểm SIFT. Nếu màu không đủ phân biệt, worker dùng toàn ảnh. Mặt nạ chỉ dùng để ghép, không thay đổi ảnh cho analyze_image hoặc inspect_region.

Xem foreground theo chỉ số ảnh từ 0. masked cho biết có dùng mặt nạ, strip cho biết có dải bị loại, kept_pct là phần trăm diện tích còn lại, keys là số điểm đặc trưng. detail_boxes gồm tối đa tám vùng có nhiều biến đổi cục bộ theo nhiều hướng, tọa độ chuẩn hóa trái, trên, phải, dưới. Các vùng này có thể chứa bóng hoặc phản sáng. Khi insufficient, chỉ dùng để kiểm tra ảnh riêng lẻ.

## Chạy độc lập trên Windows

Trong PowerShell, tại thư mục chứa Cargo.toml, dùng Rust 1.94 trở lên để biên dịch. Chạy tệp đã biên dịch không cần Cargo, Python, Node.js, GPU hay MutiS.

```powershell
cargo build --release --locked
.\target\release\spacesift.exe --version
.\target\release\spacesift.exe serve --image chair .\eval\images\14919.jpg
```

Lệnh cuối chờ thông điệp JSON-RPC từ stdin. Dán từng dòng theo thứ tự, đợi phản hồi của mỗi yêu cầu có `id`. Thông báo `notifications/initialized` không có phản hồi. Đóng stdin để kết thúc phiên.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"demo","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"analyze_image","arguments":{"image_id":"chair"}}}
```

Khi chạy như trên, không có `--model`, kết quả trong `result.structuredContent` của ảnh mẫu CC0 từ The Met (xem [danh mục](eval/manifest.csv)) được trả thêm dưới dạng JSON văn bản trong `result.content`.

```json
{"image_id":"chair","format":"image/jpeg","width":416,"height":624,"color":"RGB8","depth_status":"model_unavailable"}
```

## Bật suy luận chiều sâu

Trọng số nằm ngoài Git. Chỉ khi máy chưa có `models/model.onnx`, tải [bản ONNX lượng tử hóa](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx) một lần từ PowerShell.

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
curl.exe -fL -o models/model.onnx https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx
if ((Get-FileHash models/model.onnx).Hash -ne 'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d') { throw 'Sai SHA-256' }
```

Khởi động lại máy chủ với trọng số và gửi hai dòng bắt tay MCP như trên.

```powershell
.\target\release\spacesift.exe serve --model models/model.onnx --image chair eval/images/14919.jpg
```

Gọi dòng đầu, sau đó thay `ID` trong hai dòng tiếp theo bằng `result.structuredContent.analysis_id` vừa nhận.

```jsonl
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"analyze_image","arguments":{"image_id":"chair","preview":true}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"inspect_region","arguments":{"analysis_id":"ID","box":[0.25,0.25,0.75,0.75]}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"compare_regions","arguments":{"analysis_id":"ID","a":[0.38,0.24,0.41,0.28],"b":[0.49,0.58,0.53,0.60]}}}
```

- Máy chủ chỉ nạp trọng số khi phân tích ảnh đầu tiên. Nếu đã chỉ định đường dẫn nhưng tệp không có hoặc sai SHA-256, công cụ trả lỗi. Không tự tải hoặc thực thi mô hình tùy ý.
- `preview` mặc định tắt. Khi bật, ảnh PNG ở `result.content[1]` sáng hơn tại các vùng gần hơn. `inspect_region` gửi ảnh RGB cắt từ ảnh gốc cùng trung vị, độ phân tán và cảnh báo. Hộp là [trái, trên, phải, dưới] từ 0 đến 1, gốc ở góc trên trái của ảnh đã xoay. Mép phải và dưới loại trừ.
- `compare_regions` trả `closer` bằng `a`, `b` hoặc `unknown` và lý do. Hộp chồng lấn, quá ít điểm, lẫn nhiều lớp sâu hoặc chênh lệch nhỏ có thể dẫn tới `unknown`. Không suy ra đơn vị mm từ các giá trị này.
- Bộ nhớ đệm tối đa 24 triệu pixel gốc cộng dồn trong phiên. Khi đầy, ảnh phân tích cũ nhất bị loại. Nếu nhận `analysis_not_found`, gọi lại `analyze_image`. Hủy qua `notifications/cancelled`. Yêu cầu phân tích hết giờ sau 60 giây.

## Cấp quyền theo phiên

- Ứng dụng chủ truyền `--image <id> <đường-dẫn-tệp>` khi khởi động. Lặp tối đa 5 lần với các ID khác nhau. ID phân biệt hoa thường, gồm 1–64 chữ cái ASCII, số, dấu gạch ngang hoặc gạch dưới. Chạy `serve` không kèm ảnh vẫn kiểm tra phiên bản và liệt kê công cụ được.
- Cấp tệp từ thư mục cục bộ do ứng dụng chủ kiểm soát. Máy chủ từ chối liên kết và Windows reparse point trên đường dẫn. Máy chủ đọc bản chụp tệp khi khởi động. Muốn thay ảnh hoặc thu hồi quyền, đóng phiên và khởi động lại với danh sách mới.
- Dùng `image_id` và `analysis_id` theo phiên. Không đưa đường dẫn, URL, nhãn chấm hoặc nội dung ảnh vào yêu cầu MCP. Không lưu ảnh vào nhật ký hay gửi tới dịch vụ khác.
- Giới hạn mỗi tệp là 10 MiB, mỗi cạnh 8.192 pixel, toàn ảnh 24 triệu pixel. Khớp định dạng bằng chữ ký tệp và phần mở rộng. Bộ giải mã xử lý một yêu cầu mỗi lần. Khi gặp `decoder_busy`, chờ yêu cầu trước hoàn thành rồi thử lại.
- Khi `isError` là `true`, đọc mã lỗi ở `structuredContent.error`. Ví dụ `image_not_granted`, `link_denied`, `format_mismatch`, `file_too_large`, `image_too_large` hoặc `invalid_image`. Một tệp lỗi không làm mất quyền với các ảnh còn lại.

## Kiểm tra

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

Bộ kiểm thử khởi chạy tiến trình thật, tạo ảnh tạm và đối chiếu kích thước 30 JPEG trong `eval/images` với danh mục. Đây là kiểm thử giải mã ảnh. Phép đo AI dựng mô hình từ ảnh thuộc [quy trình đối chứng](eval/README.md).

Sau khi build release và tải trọng số, kiểm tra hủy, chạy lại và bộ nhớ đệm. Lệnh `dev` và `test` ghi lại số liệu tương ứng trong `reports/`. Chỉ dùng `dev` để chọn ngưỡng. Xem [báo cáo](reports/depth.md).

```powershell
cargo run --release --locked --offline --example evaluate -- smoke
cargo run --release --locked --offline --example evaluate -- dev
cargo run --release --locked --offline --example evaluate -- test
```
