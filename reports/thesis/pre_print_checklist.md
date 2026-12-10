# Kiểm trước khi in và nộp quyển

Bản nội dung được cập nhật ngày 26/11/2026. Tệp Word và PDF trong thư mục này là cùng một phiên bản. Dùng PDF để in sau khi hoàn tất các mục dưới đây; sau mỗi lần sửa Word cần xuất lại PDF và cập nhật mục lục.

## Các việc cần chốt trước khi in

| Việc | Hiện trạng | Cách hoàn tất |
|---|---|---|
| Giảng viên hướng dẫn, lớp, ngày nộp | Để trống theo yêu cầu | Điền thông tin thật; đối chiếu tên đề tài trên phiếu đã duyệt |
| Phiếu giao nhiệm vụ | Đang giữ chỗ | Thay bằng phiếu được duyệt và có chữ ký theo yêu cầu của khoa |
| Phân công và đóng góp | Chưa xác nhận | Hai thành viên xác nhận phần việc thực tế; không tự điền tỷ lệ |
| Mẫu và số trang của ngành | Đã đối chiếu tài liệu PTIT công khai; chưa có quy định riêng của lớp | Chốt với GVHD trước in; không lấy giới hạn của khoa khác làm quy định của ngành |
| Trang nhận xét và số quyển | Chưa xác nhận mẫu riêng | Bổ sung biểu mẫu GVHD/phản biện nếu khoa yêu cầu; chốt số bản và cách đóng bìa |
| Đánh giá độc lập theo ảnh | Chưa có đủ nhãn người | Nếu giữ mục tiêu đánh giá bởi người, nhận nhãn thật và tổng hợp theo protocol; nếu chưa làm kịp, thống nhất phạm vi với GVHD và giữ giới hạn đã ghi |
| Bản demo tích hợp hỏi ảnh mới | Giao diện công khai; GPU chưa kích hoạt/nghiệm thu | Chủ tài khoản hoàn tất xác thực và cấu hình secrets; sau đó thử M0–M4, kiểm lỗi và lưu bằng chứng |
| Nguồn đồng bộ | Bản Word/PDF mới đang ở local | Chỉ coi Drive/Docs đã cập nhật sau khi tải lên và kiểm lại bản nhận được |

## Nội dung đã kiểm trong lần cập nhật

- Giữ kết quả test M0–M3 trên đủ 1.968 câu. Không sửa phản hồi, không đổi checkpoint, không chạy lại huấn luyện.
- M4 trình bày riêng như thăm dò trên 1.407 câu validation, seed 42; chưa có kết quả test M4 hoặc seed 43/44.
- Dữ liệu bản rà ngày 18/11 đã được tính lại từ 800 dòng trên 200 ảnh: hỗ trợ M3−M2 = +0,015, CI 95% [−0,080; +0,110]. Đây là rà phụ trợ, không thay đánh giá độc lập bởi người.
- Bảng M4, CI, dữ liệu và đường dẫn nguồn đã đối chiếu với hồ sơ thực nghiệm. Hàm băm các nguồn phải khớp; xem `report_data.json`.
- Phân biệt kết quả nghiên cứu đã lưu, suy luận M1 trên T4 đã nghiệm thu và luồng đa nhánh trên ZeroGPU chưa nghiệm thu.
- Mục lục dùng trường Word; danh mục bảng/hình dùng bookmark và PAGEREF để cập nhật số trang. Giữ ảnh và công thức gốc.

## Các mẫu đã đối chiếu

1. [Mẫu hướng dẫn quyển đồ án năm 2025, Khoa Viễn thông 1, PTIT](https://tel.ptit.edu.vn/wp-content/uploads/sites/24/2025/10/Mau-huong-dan-quyen-DA-TN.-doc.pdf): đối chiếu thứ tự hồ sơ và cách trình bày. Mẫu này có yêu cầu độ dài cho đồ án nhóm của khoa đó; chưa xác định áp dụng cho Khoa học máy tính.
2. [Bản trích đồ án D19 của Trần Khánh Hưng, Khoa CNTT I, tháng 12/2023](https://cdn.tailieu.vn/files/samples/2025/20250708/nomoney3/bcvt_do_an_tran_khanh_hung_d19_httt.pdf): xem 20 trang công khai để đối chiếu bìa, trang nhận xét, mục lục và kết cấu thực nghiệm. Đây là bản lưu ở nguồn thứ ba, không phải quy định hiện hành hoặc bằng chứng đã đọc toàn quyển.
3. [Kho đồ án của Nguyễn Thành Phong, N18DCCN147, PTIT](https://github.com/Phong-Kaster/PTIT-Do-An-Tot-Nghiep): đối chiếu cách tổ chức các thành phần sản phẩm và tài liệu. Không sao chép nội dung hoặc dùng yêu cầu của PTIT TP.HCM làm quy định cho cơ sở Hà Nội.

Một kết quả tìm kiếm có tệp báo cáo của Bùi Duy Anh đã được mở để xác minh: bìa thuộc Đại học Sư phạm Kỹ thuật Hưng Yên, nên đã loại khỏi nhóm mẫu PTIT.

## In thử

In vài trang có bảng, công thức và ảnh ở tỷ lệ 100%; kiểm chữ, lề đóng gáy và độ rõ ảnh. Đối chiếu mục lục trên PDF cuối cùng. Sau khi thêm phiếu hoặc trang nhận xét, số trang có thể thay đổi; phải cập nhật lại toàn bộ trường trong Word và xuất PDF mới. Không đóng quyển từ bản PDF cũ sau khi đã sửa Word.
