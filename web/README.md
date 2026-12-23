# Giao diện hỏi đáp ảnh

Frontend Next.js/React dùng API Python của dự án. Giao diện nằm trong `web/`;
logic mô hình, kiểm ảnh, checkpoint và giải mã tiếp tục dùng package `vqa_explanation`.
Các giao diện Gradio cũ được giữ để tái lập những lần chạy trước.

```mermaid
flowchart LR
    A[Trình duyệt React] --> B[Next.js chuyển tiếp API]
    B --> C[FastAPI Python]
    C --> D[Dịch vụ M0–M4 trên GPU]
    C --> E[Kết quả đã lưu và kiểm hash]
```

## Demo React trên Colab

Gói phát hành gồm `workspace_react.zip` và notebook `15_demo_react.ipynb` đã điền SHA-256.
Mở notebook trên Colab, chọn T4 rồi chạy các ô theo thứ tự. Ô đầu tự tải
`workspace_react.zip` cùng `model_assets.zip` từ GitHub Release `demo-20261223` và kiểm
SHA-256; tải lỗi mới tìm bản sao trên Drive. Đóng gói bản mới thì tạo release mới và đổi
`RELEASE_URL` trong notebook. Liên kết **Mở Trợ lý thị giác** đưa đến giao diện React.
FastAPI phục vụ giao diện, dữ liệu nghiên cứu và suy luận trên cùng cổng qua proxy riêng của Colab.
Phiên GPU kết thúc thì liên kết hết hiệu lực. Xuất JSON hoặc HTML để giữ kết quả.

Để đóng gói lại, chạy `npm ci` trong `web/`, đặt biến môi trường `VQA_STATIC_EXPORT=1`,
chạy `npm run build`, rồi từ thư mục dự án chạy
`python scripts/package_workspace.py artifacts/react_demo/workspace_react.zip --comparison artifacts/deployment_20261129/language_comparison --assets-zip <đường-dẫn-model_assets.zip>`.
Lệnh kiểm đầy đủ adapter/manifest theo registry rồi ghim checksum và tên của cả hai
ZIP vào notebook. Đưa đúng ZIP adapter đã chọn vào bộ bàn giao, giữ riêng khỏi source.
Mỗi lần đóng gói dùng một thư mục đầu ra mới. Notebook 14 phục vụ giao diện Gradio của lần chạy cũ.

## Chạy local

Cài Python theo hướng dẫn ở README gốc, gồm extra `demo`. Tại thư mục dự án:

```powershell
.\.venv\Scripts\python.exe -B scripts/run_workspace.py
```

Mở terminal thứ hai tại `web/`:

```powershell
npm ci
npm run build
npm start
```

Truy cập `http://127.0.0.1:17880`. API nằm ở cổng 17881 và chỉ bind localhost.
Next.js chuyển tiếp `/api/` đến API; trình duyệt không truy cập trực tiếp cổng Python.
Hai tiến trình phải cùng chạy. Có thể dùng `npm run dev` khi sửa giao diện.

Mặc định chỉ xem dữ liệu nghiên cứu đã kiểm checksum từ
`artifacts/deployment_20261129/language_comparison`. Máy chỉ có source cần nhận
thêm bộ kết quả này và chỉ định `--comparison <thư-mục>`; source ZIP không chứa
ảnh hay kết quả thí nghiệm. Không có GPU thì hệ thống không tạo câu trả lời giả.

Để hỏi ảnh mới trên máy có CUDA và đủ dependency suy luận:

```powershell
.\.venv\Scripts\python.exe -B scripts/run_workspace.py --assets <thu-muc-adapter>
```

Thư mục assets phải khớp registry M0–M4 tại `configs/demo/live_models.yaml`.
Loader hiện có kiểm checksum adapter, manifest, selection và giao thức trước
khi nạp backbone. Không cần train lại để đổi giao diện. Không sao chép weights
vào `web/` và không đưa token vào biến `NEXT_PUBLIC_*`.

## Dùng GPU từ laptop

Tải ảnh bằng nút đính kèm, kéo vào ô hỏi hoặc dán từ clipboard. Ảnh chỉ được
gửi khi bấm gửi. Trang Kết quả có kết quả tập kiểm tra, đánh giá của người chấm,
thẩm định cặp ưu tiên và bảng validation; trang Ví dụ chứa phản hồi đã lưu.

Để chạy giao diện React local với GPU của dự án, ưu tiên khởi động API với
`--assets` để FastAPI nạp trực tiếp bộ adapter M0–M4 trên máy GPU hoặc T4.
`--gpu-url` là tùy chọn kết nối tới dịch vụ Gradio đã chạy trên Space hoặc
Colab khi cần tách backend GPU khỏi máy đang mở trình duyệt.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[demo]"
$env:VQA_DEMO_PASSWORD = [System.Net.NetworkCredential]::new('', (Read-Host "Mật khẩu demo" -AsSecureString)).Password
.\.venv\Scripts\python.exe -B scripts/run_workspace.py --gpu-url https://ouyangxuelili-vietnamese-vqa-live.hf.space
```

Nếu dùng Colab, thay URL trong lệnh bằng link `gradio.live` của phiên đang chạy.
Mật khẩu phải khớp dịch vụ GPU. Trình duyệt chỉ gửi đến API local. API kiểm
trạng thái và phiên bản mô hình trước khi gửi ảnh gốc, sau đó kiểm mã băm ảnh,
câu hỏi, thứ tự mô hình và bộ adapter trong phản hồi. Trang cập nhật trạng thái
mỗi 30 giây. Lần tải đầu có thời hạn 15 giây và tự thử lại tối đa bốn lần trước khi
báo lỗi. Trong lúc GPU trả lời câu vừa gửi, trạng thái hiện "GPU đang trả lời".
Khi GPU ngắt có thể giữ ảnh và câu nháp trong tab đang mở.

## Cấu trúc

| Thành phần                                     | Vai trò                                              |
| ---------------------------------------------- | ---------------------------------------------------- |
| `src/app/`                                     | Trang, font và CSS dùng chung                        |
| `src/components/workspace.tsx`                 | Hội thoại, ảnh và đối chiếu                          |
| `src/lib/use-workspace.ts`                     | Phiên, API, thử lại và bỏ kết quả đến muộn             |
| `src/components/results.tsx`, `final-results.tsx` | Trang Kết quả: test, người chấm, cặp ưu tiên, validation |
| `src/components/examples.tsx`                  | Ví dụ đã lưu                                         |
| `src/components/result-card.tsx`               | Đáp án, giải thích, lỗi ký tự và raw output          |
| `src/lib/`                                     | Kiểu dữ liệu, kiểm danh tính kết quả, xuất hội thoại |
| `../src/vqa_explanation/demo/workspace_api.py` | API trên dịch vụ M0–M4 hiện có                       |

API nhận ảnh gốc dạng base64, câu hỏi tối đa 500 ký tự và danh sách mô hình.
JPEG/PNG tối đa 6 MB, 16 triệu điểm ảnh. Response giữ SHA-256 ảnh, câu hỏi,
thứ tự mô hình, runtime và raw output. Frontend từ chối response sai danh tính.
Các lượt suy luận chia sẻ khóa GPU của `MultiModelService`; timeout HTTP không
có nghĩa phép tính trên GPU đã bị hủy.

## Hành vi và giới hạn

- Tối đa tám cuộc trò chuyện, 20 lượt mỗi cuộc trong tab đang mở. 20 lượt gần nhất được lưu trong
  IndexedDB của trình duyệt (câu hỏi, ảnh thu nhỏ, SHA-256 ảnh, phản hồi), không lưu
  ảnh gốc và không gửi lên máy chủ. Lượt mở lại sau khi tải trang chỉ để xem, không
  suy luận lại từ ảnh thu nhỏ. Xuất JSON giữ đầu ra và metadata; HTML giữ ảnh cùng
  đầu ra để đọc lại. Đây không phải cơ sở dữ liệu lịch sử theo tài khoản.
- Mỗi câu hỏi chạy độc lập trên ảnh, không gửi lịch sử như ngữ cảnh mô hình.
- Khi thay ảnh, giao diện chờ đọc xong tệp mới rồi mới cho gửi. Nếu tệp lỗi,
  chọn lại ảnh. Phím Enter và nút gửi cùng yêu cầu GPU sẵn sàng.
- Đổi cuộc trò chuyện sẽ bỏ phản hồi đến muộn. Thử lại giữ nguyên ảnh, câu hỏi,
  vị trí lượt hỏi và bản nháp đang soạn. Lượt chỉ có lỗi có thể thử lại.
- Đối chiếu dùng đúng ảnh và câu đã gửi; ảnh nháp hoặc câu chưa gửi khóa thao tác.
  Kết quả đã có được dùng lại, chỉ chạy thêm mô hình còn thiếu hoặc bị lỗi.
  Trước khi ghép kết quả, giao diện kiểm bản mô hình, bộ adapter, giao thức suy luận
  và cấu hình giải mã. Nếu phiên GPU đổi cấu hình, gửi lại câu hỏi ở lượt mới.
- Ví dụ là thumbnail và prediction đã lưu. Không dùng thumbnail làm ảnh suy luận.
  Nhóm nghiên cứu chính và thử nghiệm M4 giữ riêng, không gộp chỉ số.
- Lỗi chữ được báo ở từng trường; đầu ra gốc và chỉ số vẫn giữ nguyên trong chi tiết.
- Bản này dành cho local. Muốn công khai cần cấu hình HTTPS, xác thực, hạn mức,
  chính sách ảnh và máy GPU; không mở thẳng hai cổng local ra Internet.

## Kiểm tra

```powershell
npm run typecheck
npm test
npm run build
```

Test giao diện dùng API fixture để kiểm trạng thái và các tình huống lỗi;
không phải nghiệm thu suy luận GPU. Test Python ở `tests/unit/test_workspace_api.py`.
Kiểm thêm desktop, điện thoại, bàn phím và dữ liệu thật trên trình duyệt trước bàn giao.
