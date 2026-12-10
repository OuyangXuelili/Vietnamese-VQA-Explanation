# Báo cáo nghiên cứu

Bản nội dung hiện hành ngày 26/11/2026 được hoàn thiện từ bản Word năm chương:

- [report.pdf](report.pdf): bản đọc và in thử, 41 trang A4.
- [Kiểm trước khi in](pre_print_checklist.md): thông tin, biểu mẫu và các việc
  phải chốt trước khi đóng quyển.
- [SHA256SUMS](SHA256SUMS): checksum Word, PDF, dữ liệu và các bảng bổ sung.

Bản này bổ sung phương pháp và hai bảng kết quả M4, bảng rà phụ trợ theo ảnh,
giải thích seed, cập nhật ứng dụng tích hợp và giới hạn triển khai. Có 24 bảng
Word, gồm ba bảng bìa/phân công/chữ viết tắt và 21 bảng nội dung; tám hình.
Giữ các bảng kết quả chính và bốn công thức cũ; thêm một công thức M4.
Số liệu chính, M4 và bản rà ngày 18/11 đã đối chiếu với nguồn; 71 hash nguồn
khớp. Mục lục có 63 mục; danh mục bảng/hình có 29 mục, trỏ đúng trang.

Word đã được cập nhật trường và xuất PDF bằng Microsoft Word trên máy này;
các trang đã được xem bản render. Phần đầu đánh số La Mã, nội dung bắt đầu
từ trang 1. Phần hành chính, phiếu được duyệt và phân công thực tế vẫn chờ
bổ sung. Đánh giá người độc lập và độ đồng thuận chưa hoàn tất. Chưa xác
nhận quy định số trang riêng của lớp; 41 trang không tự chứng minh đủ điều
kiện nộp theo quy định của khoa.

[Google Docs](https://docs.google.com/document/d/1Gt2MX9FmRNixUExeFrE3OtSnqUrIeWenyT60MoFV4CU/edit)
vẫn là bản biên tập trước đó, chưa nhận các sửa ngày 26/11. Chưa đồng bộ
Word/PDF mới lên Drive. Không dùng bản Docs cũ để in thay cho PDF hiện hành.

`report.md` và `report.html` là bản thảo lịch sử theo cấu trúc tám mục.
Bản nộp hiện hành có năm chương. Khi sửa tiếp, giữ một bản biên tập chính,
cập nhật toàn bộ trường trong Word rồi xuất PDF và kiểm trang. Nếu nhập
lại vào Google Docs, cần kiểm lại bố cục và bản xuất; không dựng từ bản
thảo cũ hoặc coi bản Docs đã tự đồng bộ.

## Bảng và hình nguồn

- `figures/`: biểu đồ PNG và SVG dùng cho báo cáo hoặc slide.
- `tables/test_metrics.csv`: điểm từng lượt chạy, thang 0–1.
- `tables/paired_deltas.csv`: chênh lệch M3−M2 và CI 95%, thang 100.
- `tables/answer_transitions.csv`: trạng thái khớp EM theo seed.
- `tables/explanation_lengths.csv`: độ dài giải thích và số giải thích rỗng.
- `tables/m4_validation.csv`: điểm M1/M3/M4 trên cùng validation, seed 42.
- `tables/m4_paired_deltas.csv`: chênh lệch M4−M3/M1 và CI 95%, thang 100.
- `tables/visual_review_summary.csv`: bản rà phụ trợ ngày 18/11, không phải
  nhãn người độc lập.
- `report_data.json`: số liệu và hash nguồn dùng lập bảng.

Điểm báo cáo dùng thang 100. ± là độ lệch chuẩn mẫu qua ba seed, không phải
CI 95%. Notebook có output lịch sử giữ nguyên.
[Bộ hồ sơ ngày 19/11](../../artifacts/defense_20261119/README.md) gồm slide,
hướng dẫn trình bày, bảng test và minh chứng web có output.
