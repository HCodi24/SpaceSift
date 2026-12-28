# Hai cặp thử sau cải tiến SpaceSift · 28/12/2026

GPT-6.2-Sol Medium, bốn phiên độc lập cùng câu hỏi, ảnh đã kiểm tra SHA-256. Tối đa một lần sửa lỗi và một lượt xem lại. Không chạy bù. Ba tệp MSCAD đã được đóng gói và mở lại với nội dung khớp. Các thư mục pair-ID-base và pair-ID-space giữ lệnh, nhật ký và kết quả riêng.

| Ảnh | SpaceSift | Kết quả | Giây | Tổng token | Cache | Ngoài cache |
|---|---|---|---:|---:|---:|---:|
| 15597 | Không | Lỗi sau sửa | 190,9 | 40.261 | 3.840 | 36.421 |
| 15597 | Có | 28 chi tiết | 427,2 | 194.529 | 139.234 | 55.295 |
| 197339 | Không | 38 chi tiết | 258,3 | 59.049 | 11.520 | 47.529 |
| 197339 | Có | 44 chi tiết | 387,9 | 191.312 | 130.783 | 60.529 |

Token ngoài cache bằng đầu vào cộng đầu ra trừ đầu vào đã cache, không quy đổi ra tiền. Cả hai phiên có công cụ nhận chiều sâu và review_2d. Tám lần gọi thành công, không thấy decoder_busy. Không có lượt compare_regions nên chưa đo tác dụng gộp cặp. Ba phiên cần sửa plane.label. Thời gian đo khi chạy đồng thời.

Ảnh ghép theo thứ tự gốc, không, có. Nhận xét trực quan sau khi xáo vị trí, người xem đã biết trạng thái dựng và số chi tiết. Chưa chấm độc lập từng quan hệ gần–xa.

- [Ghế 15597](15597.jpg) bản không dùng đo sâu 732,981 mm so với 730 mm tự khai báo nên không qua xác minh. Bản có thể hiện lò xo, tay vịn, chân cong và lưng ngả, đệm rách còn đơn giản. Không so chi phí hai quy trình như hai bản hoàn tất.
- [Bàn 197339](197339.jpg) cả hai có bốn chân, yếm, mặt và tấm nâng. Bản có sát họa tiết mặt bàn và viền yếm hơn. Rộng × sâu lần lượt 1050 × 650 và 1100 × 600 mm so với 1130 × 692 mm. Bản có sát chiều rộng hơn, kém chiều sâu hơn. Không chấm theo chiều cao vì tấm nâng đang mở. Thêm 13.000 token ngoài cache (+27,4%) và 129,6 giây, chưa đạt mục tiêu tăng tối đa 10%.

Chỉ một cặp có đủ hai bản thành công. Chưa thể suy rộng hay quy kết thay đổi cho riêng thuật toán hình học.
