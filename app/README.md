# Demo

Ứng dụng chính ở `space/app.py`, giao diện ở `space/interface.py` và
`space/style.css`. Logic suy luận, đối chiếu và trạng thái hội thoại ở
`src/vqa_explanation/demo/`. Xem [hướng dẫn demo](../docs/demo.md).

Local, Colab notebook 14 và Docker `workspace_gpu` chạy cùng ứng dụng.
Một màn hình chat có bộ chọn M0–M4, ảnh đang dùng, ví dụ đã lưu và đối chiếu
cùng câu hỏi. Thanh điều hướng mở phần hỏi ảnh, kết quả nghiên cứu và thông tin dự án.

```powershell
python -m pip install -r requirements-workspace.txt
python app/space/app.py --results-only --comparison-dir artifacts/deployment_20261127/comparison
```

Ảnh mới cần GPU và M1–M4 đã kiểm hash. Thay `--results-only` bằng
`--assets-dir /path/to/multi_assets`, hoặc `--download-assets /path/to/cache`
để lấy đúng revision trong registry. Không huấn luyện khi khởi động.

Ví dụ đã lưu giữ nguyên raw output; ảnh thu nhỏ chỉ dùng hiển thị.
Đối chiếu ảnh mới kiểm SHA-256 của tệp gốc và câu hỏi. Mỗi câu hỏi được
xử lý độc lập, lịch sử chưa được đưa vào prompt. Chi tiết lưu cả lỗi.

`static/comparison.*` dùng chung cho trang tĩnh và mục kết quả tích hợp.
`scripts/package_comparison.py` xuất prediction và ảnh đã kiểm theo từng nhóm;
không ghép nhóm M0–M3 với nhóm thăm dò M1/M3/M4.

`static/demo.*`, `scripts/run_demo.py` và notebook 07/13 là luồng FastAPI M1
trước đây, giữ để tái lập. Không cần mở thêm chúng khi dùng ứng dụng chính.
