# SpaceSift — Quy tắc đối chứng ảnh đơn, phiên bản 1

## Nguồn và phạm vi

30 ảnh JPEG từ The Metropolitan Museum of Art, New York. Chỉ dùng hồ sơ có isPublicDomain=true và primaryImageSmall trên images.metmuseum.org. Hình và dữ liệu gốc thuộc chương trình Open Access CC0 của The Met.
- Chính sách: https://www.metmuseum.org/about-the-met/policies-and-documents/open-access
- API: https://metmuseum.github.io/
- Hồ sơ từng vật: https://collectionapi.metmuseum.org/public/collection/v1/objects/{id}
- Nguồn tải cụ thể, mã hiện vật và SHA-256 có trong manifest.csv. Ảnh gốc ở images/{id}.jpg. Không có kênh chiều sâu. Một số ảnh tư liệu đen trắng. Khi cần đầu vào RGB, giải mã thành ba kênh và không tô màu.
- Đây là ảnh nội thất bảo tàng, phần lớn có nền đơn giản. Kết quả không đại diện cho mọi ảnh điện thoại hay phòng nhiều vật. Không dùng để nghiệm thu độ chính xác chế tạo.

## Dữ liệu cố định

1. manifest.csv có một hàng cho mỗi vật. dev gồm 4 ghế, 2 bàn, 4 kệ hoặc tủ sách. test gồm 8 ghế, 8 bàn và 4 kệ hoặc tủ sách. Không chuyển vật giữa hai tập sau khi xem kết quả. front gồm cả góc gần chính diện. Kích thước là số đo danh mục theo thứ tự cao, rộng, sâu quy đổi từ cm sang mm, không phải phép đo từ ảnh. Số đo tổng thể có thể khác dáng đang mở, ví dụ tấm nâng của bàn 197339. Không lấy kích thước đồ vật rời đặt lên kệ làm kích thước kệ.
2. annotations.csv ghi bộ phận theo nhóm chức năng. visible_parts_n cộng số lượng ở đầu mỗi mục, tính cả phần lộ một phần. Cụm chạm, cụm nan hoặc bộ giằng được tính như một cụm khi ghi như vậy. Không tính từng họa tiết. occlusion_vi mô tả vùng thiếu thông tin, không phải đáp án cho mặt khuất. r1 đến r8 là tâm vùng trên ảnh hiển thị, pixel nguyên, gốc trên trái từ 0, x sang phải và y xuống dưới. Dùng cửa sổ 5 × 5 pixel quanh mỗi tâm. Hộp chuẩn hóa là [(x-2)/W,(y-2)/H,(x+3)/W,(y+3)/H], mép phải và dưới loại trừ. Không mở rộng hộp tùy theo kết quả mô hình.
3. pairs.csv ghi hai vùng a,b và đáp án closer tương đối theo camera. a là vùng thứ nhất gần hơn, b là vùng thứ hai gần hơn. unknown nghĩa là không đủ căn cứ phân biệt, kể cả hai điểm gần đồng phẳng. Mỗi ảnh có sáu cặp rõ và một cặp mơ hồ. Các cặp dùng chung vùng nên không phải mẫu thống kê độc lập. Chia theo vật, không chia ngẫu nhiên từng cặp.

Nhãn vùng và bộ phận là nhận định thị giác từ ảnh do trợ lý gán, không phải số đo cảm biến hoặc nhãn của The Met. Nên đối soát độc lập trước khi dùng làm chuẩn công bố, nhất là cạnh mảnh, kính, vân phản chiếu và chân bị khuất. Ghi lại mọi sửa nhãn trước khi mở kết quả. Không tinh chỉnh ngưỡng trên test.

## Cách chạy nhánh A

Dùng một phiên mới cho từng ảnh với cùng nguồn AI, phiên bản, mức suy luận, giới hạn và thiết lập MSCAD. Tắt SpaceSift. Chỉ đưa duy nhất nội dung JPEG, tên trung tính và lời yêu cầu sau. Không cho mô hình tiếp cận kho, nhãn, URL, tên hiện vật, mã ảnh hoặc số đo danh mục. Mỗi mô hình phải được dựng và tự kiểm tra theo luồng MSCAD đang dùng.

> Hãy dùng MSCAD dựng mô hình 3D có thể chỉnh sửa của món đồ nội thất chính trong ảnh. Giữ tỷ lệ, cấu trúc, các khoảng hở và bộ phận nhìn thấy. Bỏ qua phông nền và vật rời đặt trên đồ nội thất. Nêu rõ kích thước giả định và phần bị khuất. Kiểm tra lại bản dựng theo ảnh gốc.

Ghi mỗi lần chạy, bao gồm lỗi. Lưu riêng lệnh CAD, bản dựng và ảnh bốn góc nếu có. Giữ kết quả test tách khỏi dữ liệu phát triển. Không ghi khóa API hoặc thông tin cá nhân. Nếu chưa chạy, để trống các phép đo và ghi not_run. Khi chạy B chỉ thay đổi việc cấp SpaceSift. Nếu phiên bản thay đổi, chạy lại cả A và B.

## Chấm điểm

- Với cặp rõ, độ chính xác bằng số đúng chia số trả lời a hoặc b. Độ phủ bằng số trả lời a hoặc b chia tổng số cặp rõ. Mẫu số bằng 0 thì ghi chưa có kết quả. Ghi riêng số lần kết luận a hoặc b trên các cặp unknown. Mục tiêu trên test là ít nhất 85% đúng trong số trả lời và độ phủ ít nhất 80%.
- Chấm CAD khi không biết nhánh. Một ảnh đạt nếu dựng thành công, đủ nhóm bộ phận theo số lượng, đúng quan hệ trước–sau của các vùng rõ khi nhìn từ hướng ảnh gốc. Kiểm tra ở góc khác nếu cần. Mô hình không dựng được tính là không đạt. Ghi lỗi thiếu phần, sai quan hệ, bịa phần khuất, tỷ lệ W/H và D/H so với số đo, thời gian và số lượt sửa. Không chấm dung sai mm khi không cấp tỷ lệ.
- So sánh theo cặp vật thể. B cần nhiều hơn A ít nhất 3 ca đạt trong 20 ảnh và không tăng số lần dựng lỗi. Chưa đủ lượt không được công bố tỷ lệ thành công hoặc lợi ích của SpaceSift.
