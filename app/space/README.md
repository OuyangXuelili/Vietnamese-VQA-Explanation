---
title: VQA tiếng Việt
sdk: gradio
sdk_version: 6.9.0
python_version: 3.12
app_file: app.py
suggested_hardware: zero-a10g
---

# VQA tiếng Việt

Ứng dụng có hỏi đáp bên trái và vùng ảnh bên phải. Chọn ảnh, nhập câu hỏi
rồi gửi; mặc định dùng M1, có thể đổi sang M0–M4. Thanh điều hướng mở
phần hỏi ảnh, kết quả nghiên cứu và thông tin dự án.
Phần kết quả đọc các đầu ra đã khóa. Phần ảnh mới
dùng chung backbone Qwen2.5-VL-3B-Instruct và đổi adapter; M0 tắt adapter.
Không huấn luyện khi khởi động.

GPU dùng chung có hàng chờ và hạn mức theo ngày. Ảnh mới dùng FP32/NF4;
kết quả benchmark FP16 giữ riêng. M4 mới là thử nghiệm thăm dò trên
validation; vài ảnh demo không thay đánh giá chất lượng.

`deployment.json` ghim source và revision tài nguyên. Source ZIP và từng
tệp tài nguyên đều được kiểm checksum trước khi nạp. Trọng số nằm trong
kho riêng tư; không có trong mã nguồn công khai.

Cần hai Space secrets để kích hoạt suy luận: `VQA_M1_TOKEN` chỉ đọc kho
tài nguyên và `VQA_DEMO_PASSWORD` cho tài khoản demo. Tên token được giữ
để tương thích cấu hình cũ; kho tài nguyên hiện chứa M1–M4.
Thiếu cấu hình thì phần kết quả vẫn mở, ô nhập ảnh mới bị khóa. Chỉ ghi
đã nghiệm thu GPU sau khi kiểm được các mô hình trên hosting thật.

Ảnh tải lên được dùng để xử lý câu hỏi. Không tải ảnh có thông tin riêng tư.
Nguồn nghiên cứu: [ViVQA-X](https://github.com/duongtruongbinh/ViVQA-X),
[COCO](https://cocodataset.org/) và
[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).


Gói triển khai kèm `comparison.json` chứa ví dụ và ảnh thu nhỏ đã kiểm.
Checksum được ghim trong `deployment.json`. Các mục dùng chung một trang,
không tải trang so sánh từ dịch vụ khác. Khi đóng gói, truyền
`--comparison-dir` cho `scripts/package_space.py` để kèm bộ kết quả.

Đầu vào mới nhận JPEG/PNG tối đa 6 MB. Tệp gốc được kiểm và gửi vào
mô hình; ảnh xem trước chỉ phục vụ hiển thị. Khi đang xử lý, các ô nhập
tạm khóa để kết quả khớp đúng ảnh và câu hỏi đã gửi. Đầu ra gốc được
giữ trong Thông tin phiên và đầu ra gốc, gồm cả câu sai và lỗi định dạng.

Hỏi tiếp dùng lại ảnh vừa gửi; mỗi lượt vẫn suy luận độc lập. Lịch sử chỉ
có trong phiên đang mở, tối đa tám hội thoại với 20 lượt mỗi hội thoại.
Lỗi không xóa câu hỏi hoặc ảnh. API `/compare` giữ tương thích với client cũ.


Local, notebook 14 và Docker `workspace_gpu` chạy cùng `app.py` này.
Màn hình mở đầu có ví dụ thật từ bộ kết quả đã kiểm. Chọn ví dụ để xem
câu trả lời nguyên văn hoặc đổi mô hình; nhãn “Kết quả đã lưu” phân biệt
với suy luận mới. Sau một lượt trả lời, bấm “So sánh câu trả lời” để
chạy các mô hình trên cùng ảnh và câu hỏi, hoặc đối chiếu đúng ví dụ đã lưu.
Chi tiết giữ payload trả lời, đối chiếu và lỗi. Chuyển hội thoại không chờ GPU;
phản hồi đến muộn của hội thoại đã rời khỏi sẽ không ghi vào hội thoại khác.


Lưu kết quả xuất HTML có ảnh của lượt gần nhất và JSON giữ nguyên payload.
Ảnh mới chưa gửi được đánh dấu riêng, khóa lưu và đối chiếu để tránh lẫn
với kết quả ảnh cũ. Lịch sử trong giao diện không được đưa vào prompt.
