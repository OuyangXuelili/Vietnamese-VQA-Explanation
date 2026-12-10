# Triển khai demo và trang kết quả

Web nhận ảnh JPEG/PNG và câu hỏi tiếng Việt, trả đáp án cùng lời giải thích
từ mô hình đã chọn. Bản final dùng frontend Next.js/React/TypeScript và API
FastAPI. `app/space/` cung cấp entry point Gradio cho Space, Docker và các
phiên tái lập. M0–M4 dùng chung backbone và bộ adapter đã khóa.
Không huấn luyện lại khi triển khai. Trên máy chủ GPU riêng, người dùng chỉ
cần trình duyệt và laptop này có thể tắt khi dịch vụ máy chủ còn hoạt động.

## Dùng thử miễn phí trước

Trang kết quả đã công khai tại
[Hugging Face Spaces](https://huggingface.co/spaces/Ouyangxuelili/vietnamese-vqa-explanation).
Trang này đọc kết quả đã lưu của hai nhóm thí nghiệm; không sinh đáp án cho
ảnh mới và vẫn mở được khi laptop hoặc Colab tắt.

Kiểm phương án không cần thẻ ngày 25/11/2026:

| Dịch vụ | Phạm vi miễn phí | Giới hạn với dự án |
|---|---|---|
| [Render Free](https://render.com/hosting/docker) | Chạy web hoặc Docker, không cần thẻ | CPU; ngủ sau 15 phút không có truy cập. Không chạy được luồng M1 yêu cầu CUDA hiện tại |
| [Azure for Students](https://azure.microsoft.com/en-us/free/students/) | Máy ảo và tín dụng 100 USD trong 12 tháng, không cần thẻ | Phải đủ điều kiện và xác minh sinh viên; máy ảo miễn phí không có GPU cho M1 |
| [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) | GPU dùng chung cho ứng dụng Gradio; tài khoản cá nhân đủ điều kiện được tạo tối đa hai Space miễn phí | Có hàng chờ và hạn mức sử dụng theo ngày; cần kiểm tương thích suy luận thật |

Không coi hosting CPU là phương án thay thế trực tiếp cho GPU. Hạn mức
ZeroGPU là thời gian tính toán, không phải thời hạn tồn tại của đường dẫn
web. Chưa đăng ký Oracle hoặc khởi tạo VPS mới.

[Space M0–M4 dùng ZeroGPU](https://huggingface.co/spaces/Ouyangxuelili/vietnamese-vqa-live)
đã qua bước build nhưng còn thiếu cấu hình khóa đọc kho model riêng và
mật khẩu demo. Chưa có lượt suy luận GPU thành công trên Space này, vì vậy
trang so sánh chưa gắn nút dẫn sang dịch vụ đó. Kiểm CPU và build qua
không thay cho nghiệm thu ảnh mới.

Trang đối chiếu M0–M4 có thể triển khai bằng hosting tĩnh miễn phí và hoạt
động khi Colab tắt. Web hỏi ảnh mới dùng GPU; notebook 15 mở giao diện React
final trên Colab. Notebook 14 giữ giao diện Gradio cho phiên tái lập.
Hai phần có liên kết qua lại khi chạy cùng máy chủ; bản tĩnh có thể đặt
link HTTPS của phiên M1 bằng `--live-url`, không đưa mật khẩu vào link.

Xuất trang kết quả từ prediction và metric đã khóa:

```powershell
.venv/Scripts/python.exe -B -X utf8 scripts/package_comparison.py --output-dir artifacts/comparison_web/site_v1
```

Lệnh kiểm nguồn bằng SHA-256, đủ prediction, protocol trong từng nhóm,
chỉ số đầy đủ và hash ảnh mẫu. Không nạp mô hình hoặc chạy lại BERTScore.
Đầu ra gồm bản nhiều tệp để gắn vào FastAPI, `standalone.html` tự chứa để
đọc ngoại tuyến, `provenance.json` và Dockerfile của trang kết quả.
Giữ thư mục đầu ra mới cho mỗi bản xuất.

Với Hugging Face Static Space, tải `standalone.html` và `README.md` từ gói
lên Space. README chọn `sdk: static`, `app_file: standalone.html`.
Không tải adapter, mật khẩu hoặc toàn bộ repo lên trang tĩnh.

Để dùng hai phần trong cùng web hiện có, thêm
`--comparison-dir artifacts/comparison_web/site_v1` vào lệnh `run_demo.py`;
cũng có thể đặt biến `VQA_COMPARISON_SITE`. Máy chủ phục vụ phần so sánh
tại `/comparison/`, giữ xác thực của web và từ chối tệp bị đổi hash.
Notebook 13 đang có output giữ nguyên; bản đã chạy chưa tự nhận tham số mới.

Docker của trang kết quả chỉ cần Nginx:

```powershell
docker build -t vietnamese-vqa-results artifacts/comparison_web/site_v1
docker run --rm -p 127.0.0.1:8080:80 vietnamese-vqa-results
```

Docker GPU phía dưới vẫn dành cho suy luận ảnh mới. Bản Docker trang kết
quả không chạy mô hình. Ngày 26/11 Docker Linux đã hoạt động trên laptop;
nghiệm thu container CPU và suy luận GPU được ghi riêng ở phần trạng thái.

[Notebook 14](../notebooks/14_demo_workspace.ipynb) là luồng Gradio tái lập dùng
GPU Colab để hỏi ảnh mới và Cloudflare để tạo link HTTPS có mật khẩu. Chỉ chạy notebook này,
không chạy lại 06/07 hoặc train. Người nhận link không cần tài khoản dự án.

Link tồn tại cùng runtime Colab; khi phiên ngắt, web dừng. Đây là cách
dùng thử miễn phí, còn cấu hình Docker bên dưới dành cho máy chủ GPU
riêng. [Các bước và cách mở lại link](demo.md#link-dùng-thử-miễn-phí-bằng-colab).

## Trạng thái

Ngày 29/11, web chung đã kiểm upload ảnh gốc, hỏi tiếp và đối chiếu M0–M4
trên Colab T4. Cấu hình khởi động và giải mã demo được mô tả trong
[hướng dẫn demo](demo.md#khởi-động-lại-và-cấu-hình-ngôn-ngữ).
Đây là phiên Colab tạm, chưa nghiệm thu ZeroGPU hoặc máy chủ GPU độc lập.

- Ứng dụng chung ở `app/space/` có ba mục: kết quả nghiên cứu, thử ảnh mới
  với bộ chọn M0–M4 và phương pháp. `demo/multi_model.py` dùng chung một
  backbone, đổi adapter trong khóa xử lý chung; M0 tắt adapter. Không nạp
  năm backbone hoặc đổi checkpoint nghiên cứu.
- Tài nguyên M1–M4 đã đối chiếu hash với manifest validation trước khi
  đóng gói. M2/M3 dùng checkpoint-375 của nghiên cứu chính seed 42;
  M4 dùng adapter của lượt nâng cấp 05/11. Suy luận ảnh mới thống nhất
  FP32/NF4; không ghi kết quả này đè lên benchmark FP16.
- Chưa nghiệm thu suy luận M0–M4 trên ZeroGPU. Thiếu khóa đọc tài nguyên
  hoặc mật khẩu thì ứng dụng chỉ mở phần kết quả và khóa nút chạy ảnh mới.
  Cần kiểm từng mô hình, lỗi đầu vào, hàng chờ và khởi động lại trên hosting
  trước khi gọi toàn bộ demo đã hoàn tất.

- Web M1 đã qua [nghiệm thu FP32 trên T4 ngày 18/11](../artifacts/demo_acceptance_20261118/README.md):
  32 ảnh validation ngoài gallery, nạp lại mô hình và phục hồi giao diện.
  NF4 vẫn giữ trọng số 4-bit; FP32 là độ chính xác tính toán.
- Gói triển khai gồm source, cấu hình Docker và bộ tài nguyên M1 riêng.
  Bộ tài nguyên chứa adapter, hồ sơ validation và 12 ảnh cho chế độ xem lại.
  Không đóng gói toàn bộ dữ liệu huấn luyện hay optimizer.
- Cấu hình triển khai chưa được nghiệm thu trên máy chủ GPU độc lập.
  Kiểm CPU, kiểm checksum và `docker compose config` không chứng minh
  container đã nạp được mô hình hoặc web đã có địa chỉ công khai.
  Khi nghiệm thu máy chủ mới, cần chọn rõ profile và kiểm
  `inference_protocol` qua API. [Lệnh chọn FP32](demo.md#gpu-hỏi-ảnh-mới)
  dùng `--loading-profile configs/inference/diagnostic_fp32.yaml`;
  không truyền cờ này thì CLI giữ precision của validation.
- Docker Linux đã hoạt động trên laptop ngày 26/11. Chưa có GPU CUDA
  local; không suy từ build hoặc kiểm CPU thành container GPU đã qua.
- Ngày 26/11 đã build và chạy target `web` bằng Python 3.11/Linux,
  UID 10001, filesystem và hai bộ tài nguyên chỉ đọc. Kiểm mật khẩu trên
  các route, 12 output M1 nguyên bản, ảnh, hai nhóm so sánh, từ chối gọi
  suy luận ở replay và phục hồi cùng identity sau restart đều qua.
  Container Nginx của trang so sánh cũng qua HTTP và restart; HTML đọc
  lại khớp hash gói. Đây là nghiệm thu container CPU trên laptop,
  chưa phải dịch vụ công khai hoặc container GPU.

## Các thành phần

| Thành phần | Vai trò |
|---|---|
| `scripts/package_demo.py` | Đối chiếu adapter với M1 đã khóa, chép tài nguyên, kiểm hash và xuất manifest |
| `deploy/Dockerfile` | `workspace` xem ví dụ CPU; `workspace_gpu` suy luận M0–M4. `web`/`gpu` giữ luồng M1 cũ |
| `deploy/compose.yaml` | Chạy một dịch vụ, một GPU, nạp tài nguyên chỉ đọc và giữ cache backbone |
| `scripts/check_demo_health.py --workspace` | Kiểm xác thực, chế độ và registry M0–M4 |
| `deploy/Caddyfile.example` | Mẫu chuyển tiếp HTTPS trên máy chủ có tên miền |
| `app/space/` | Cùng giao diện Gradio chạy từ source local/GPU hoặc gói Hugging Face |
| `configs/demo/live_models.yaml` | Danh tính, hash adapter và manifest M1–M4 đã khóa |
| `scripts/package_space.py` | Ghép source đã kiểm và revision tài nguyên thành gói Space; không chứa trọng số hoặc khóa |

Gói Space dùng source release mới và revision bất biến của kho tài nguyên:

```powershell
.venv/Scripts/python.exe -B -X utf8 scripts/package_space.py --source artifacts/releases/TEN_RELEASE/TEN_RELEASE.zip --assets-revision REVISION_40_KY_TU --comparison-dir artifacts/deployment_20261127/comparison --output-dir artifacts/deployment/TEN_GOI_MOI
```

Thay các giá trị viết hoa bằng đường dẫn và revision thật. Lệnh từ chối
source không khớp code/registry đang dùng. Tải các tệp trong gói lên cùng
một Space Gradio, chọn ZeroGPU miễn phí và cấu hình secrets trong Settings.
Không tải thư mục tài nguyên riêng vào Space công khai.

Để dùng bộ M1–M4 đã có trên máy GPU mà không tải lại từ Hub, chạy
`python app/space/app.py --assets-dir /path/to/multi_assets`. Kiểm trước
bằng cùng lệnh có thêm `--inspect-assets`. Chi tiết môi trường, mật khẩu
và chế độ chỉ xem tại [hướng dẫn demo](demo.md#chọn-file-để-demo).
Không sửa notebook cũ hoặc chạy train để mở giao diện này.

Giữ nguyên các giới hạn API: một yêu cầu suy luận tại một thời điểm,
ảnh tối đa 6 MB và 16 triệu điểm ảnh, câu hỏi tối đa 500 ký tự.
Đầu ra lỗi vẫn được giữ nguyên. Chế độ xem lại không nhận suy luận ảnh mới.

## 1. Chuẩn bị tài nguyên

Bộ tài nguyên hiện hành có `m1/`, `m2/`, `m3/`, `m4/`; mỗi thư mục chứa
adapter và `validation_manifest.json`, riêng M1 có `selection.json`.
Các tệp phải khớp `configs/demo/live_models.yaml`. Không dùng bộ đóng gói
M1 cũ làm thư mục tài nguyên đa mô hình.

```bash
python app/space/app.py --assets-dir /srv/vqa/multi_assets --inspect-assets
```

Có thể dùng `--download-assets /srv/vqa/multi_assets` thay `--assets-dir`
để lấy revision kho tài nguyên đã ghim trong registry. Nếu kho riêng tư,
đặt biến `VQA_M1_TOKEN` chỉ đọc; không ghi token vào source hoặc lệnh.
Hash từng tệp được kiểm trước nạp. Lệnh tải sẽ nạp mô hình và mở web;
chỉ chạy trên máy GPU đã cài dependency.

Bộ kết quả được xuất bằng `scripts/package_comparison.py`; có `data.json`,
`provenance.json` và ảnh mẫu. Giữ nguyên bộ đã kiểm và mount chỉ đọc.

```bash
python -m pip install -r requirements-workspace.txt
python app/space/app.py --results-only --comparison-dir /srv/vqa/comparison
```

Lệnh CPU chỉ đọc kết quả, không sinh đáp án cho ảnh mới.

## 2. Chuẩn bị máy chủ

Cần máy Linux có GPU NVIDIA, driver hỗ trợ bộ PyTorch/CUDA đã ghim của
dự án, Docker Engine, Docker Compose và NVIDIA Container Toolkit.
T4 16 GB là cấu hình đã dùng cho demo trước đây; máy chủ khác cần kiểm lại.
Tài liệu cài driver/runtime theo [NVIDIA](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
và [cấp GPU cho Compose](https://docs.docker.com/compose/how-tos/gpu-support/).

Chép source và bộ tài nguyên đã kiểm sang máy chủ. Giữ chúng ở hai thư mục
riêng, ví dụ `/srv/vqa/source` và `/srv/vqa/multi_assets`. Tài khoản UID 10001
trong container cần đọc được bộ tài nguyên. Cache backbone nằm trong volume
`hf_cache`, không tải lại mỗi lần khởi động dịch vụ.

Đặt các biến sau trong `$HOME/.config/vqa-demo.env`, ở ngoài repo:

```dotenv
VQA_DEMO_ASSETS=/srv/vqa/multi_assets
VQA_COMPARISON_DIR=/srv/vqa/comparison
VQA_DEMO_PASSWORD=thay_bang_mat_khau_rieng
```

Dùng mật khẩu riêng, không dùng chuỗi ví dụ. Giới hạn quyền đọc tệp:

```bash
chmod 600 "$HOME/.config/vqa-demo.env"
```

## 3. Khởi động và kiểm tra

Từ thư mục source trên máy chủ:

```bash
python app/space/app.py --assets-dir /srv/vqa/multi_assets --inspect-assets
docker compose --env-file "$HOME/.config/vqa-demo.env" -f deploy/compose.yaml config --quiet
docker compose --env-file "$HOME/.config/vqa-demo.env" -f deploy/compose.yaml up --build --wait --wait-timeout 900
docker compose --env-file "$HOME/.config/vqa-demo.env" -f deploy/compose.yaml ps
```

Lệnh Python kiểm tài nguyên cần môi trường dự án đã cài. Nếu máy chủ chỉ
có Docker, build image rồi kiểm tài nguyên trong container trước khi chạy:

```bash
docker compose --env-file "$HOME/.config/vqa-demo.env" -f deploy/compose.yaml build
docker compose --env-file "$HOME/.config/vqa-demo.env" -f deploy/compose.yaml run --rm --no-deps --entrypoint python vqa app/space/app.py --assets-dir /assets --inspect-assets
```

Lần đầu cần tải backbone nên thời gian chờ còn phụ thuộc mạng. Nếu lệnh
`up --wait` hết thời gian, đọc log để phân biệt đang tải với lỗi nạp model;
không khởi chạy thêm một dịch vụ song song.

Compose chỉ mở cổng trên `127.0.0.1` của máy chủ. Kiểm riêng qua SSH:

```bash
ssh -L 7860:127.0.0.1:7860 tai_khoan@dia_chi_may_chu
```

Sau đó mở `http://127.0.0.1:7860` trên laptop và đăng nhập bằng tên `demo` và mật khẩu đã đặt. Nếu dịch vụ không lên, đọc `docker compose ... logs vqa`.
Không in hoặc gửi tệp mật khẩu trong log bàn giao.

## 4. Mở HTTPS và nghiệm thu

Khi cần địa chỉ cho giảng viên, trỏ tên miền về máy chủ và cấu hình Caddy
trên chính máy đó theo `deploy/Caddyfile.example` và
[tài liệu reverse proxy của Caddy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy).
Thay tên miền ví dụ
bằng tên đã có. Giữ ứng dụng sau HTTPS và xác thực của demo.
Chưa cần mua máy chủ hoặc tên miền chỉ để xem bản local.

Trước khi dùng để bảo vệ, phải kiểm đủ các mục sau trên dịch vụ thật:

1. `python scripts/check_demo_health.py --workspace` qua xác thực và báo đủ M0–M4, đúng revision.
2. Gửi ba ảnh mới đã định trước; kiểm M0–M4, đối chiếu cùng ảnh/câu hỏi và lưu đầu ra gốc cùng thời gian.
3. Khởi động lại dịch vụ, xác nhận nạp đúng adapter và trả lời lại được.
4. Kiểm ảnh hỏng, câu hỏi trống, hai yêu cầu đồng thời và thời gian chờ.
5. Đăng nhập sai bị từ chối; tên miền HTTPS hoạt động từ máy khác.

Ghi lại cấu hình máy, source, manifest tài nguyên, lệnh chạy và kết quả.
Chỉ khi qua các bước này mới ghi web đã triển khai. Thời gian demo trên
Colab trước đây không thay cho phép đo trên máy chủ mới.

Để dừng dịch vụ, dùng `docker compose ... down` với cùng tệp cấu hình.
Giữ volume cache và bộ tài nguyên để khởi động lại; không dùng `down -v`
nếu vẫn cần cache đã tải.
