# Demo hỏi đáp hình ảnh

Demo nhận một ảnh và câu hỏi tiếng Việt, trả đáp án cùng lời giải thích.
Demo final dùng frontend Next.js/React/TypeScript trong `web/`, FastAPI trong
`scripts/run_workspace.py` và một backbone phục vụ M0–M4 trên T4. Adapter
được đổi lần lượt, M0 tắt adapter. `app/space/app.py` giữ entry point Gradio
cho Space, Docker và tái lập phiên cũ.

## Chọn file để demo

| Mục đích | Cách chạy |
|---|---|
| Demo final hỏi ảnh mới và đối chiếu M0–M4 bằng GPU Colab | [15_demo_react.ipynb](../notebooks/15_demo_react.ipynb) |
| Tái lập giao diện Gradio hoặc chạy Space/Docker | [14_demo_workspace.ipynb](../notebooks/14_demo_workspace.ipynb) |
| Xem ví dụ và kết quả đã lưu trên CPU | `python app/space/app.py --results-only --comparison-dir /path/to/comparison` |
| Hỏi ảnh trên GPU local | `python app/space/app.py --assets-dir /path/to/multi_assets --comparison-dir /path/to/comparison` |
| Đóng gói cùng ứng dụng lên máy chủ GPU | Target `workspace_gpu` trong [Docker](deployment.md) |
| Kiểm kỹ thuật riêng của M1 trước đây | [06_demo_live.ipynb](../notebooks/06_demo_live.ipynb) |

Chỉ mở một ứng dụng và một runtime. Notebook 07/13 và `scripts/run_demo.py`
giữ luồng M1 cũ để tái lập các lần demo trước; không cần chạy cùng notebook 15.
Notebook có output đã chạy giữ nguyên. Không chạy lại train hoặc validation.

Cài `requirements-workspace.txt` để xem kết quả trên CPU. Demo React trên T4
cài thêm `requirements-cloud-demo.txt`. Gradio 6.9.0 chỉ thuộc entry point
`app/space/` dùng cho Space, Docker và phiên tái lập.
Luồng M1 đã qua nghiệm thu T4 trước đây; giao diện mới đa mô hình cần
nghiệm thu suy luận M0–M4 trên runtime GPU trước khi dùng để bảo vệ.

Trên môi trường CUDA đã cài bộ suy luận và Gradio 6.9.0, dùng bộ tài nguyên
M1–M4 có layout và hash theo `configs/demo/live_models.yaml`:

```bash
python app/space/app.py --assets-dir /path/to/multi_assets --inspect-assets
python app/space/app.py --assets-dir /path/to/multi_assets
```

Lệnh đầu kiểm toàn bộ adapter/manifest/selection trên CPU rồi thoát;
không chứng minh suy luận GPU đã chạy. Lệnh sau nạp cùng bộ mô hình vào
GPU và mở `http://127.0.0.1:7860`. Tệp đã có local không cần token Hub.
Đặt `VQA_DEMO_PASSWORD` trước khi dùng `--host 0.0.0.0`, rồi đặt dịch vụ
sau HTTPS. Tên đăng nhập Gradio là `demo`. Không đưa mật khẩu vào lệnh,
URL hoặc source.

`python app/space/app.py --results-only` mở giao diện với nút suy luận bị
khóa, không tải model. Thêm `--comparison-dir` trỏ tới bộ kết quả đã xuất
để xem ngay trong tab so sánh, không cần trang hosting khác. Gói Space
đọc `comparison.json` đã kiểm checksum; bản tĩnh ngoại tuyến dùng
`standalone.html`. Thiếu dữ liệu thì giao diện báo rõ và chỉ đưa link
đến trang nghiên cứu, không tạo kết quả thay thế.
Ảnh tải lên giữ byte gốc cho kiểm JPEG/PNG, 6 MB và ảnh động trước khi
dịch vụ chuẩn hóa RGB. Đầu ra benchmark và output notebook giữ nguyên.

Nếu đầu ra chứa chữ Hán, chữ Nhật, chữ Kirin hoặc các hệ chữ ngoài Latin
được bộ kiểm nhận diện, web bổ sung cảnh báo. Văn bản gốc vẫn giữ nguyên.
Đây là kiểm hệ chữ, không xác nhận toàn bộ câu đúng tiếng Việt hoặc đúng ảnh;
tên nước ngoài viết bằng Latin và chữ trích từ ảnh vẫn cần đọc theo ngữ cảnh.

Để chuyển web khỏi phiên Colab, dùng [hướng dẫn triển khai](deployment.md).
Cấu hình Docker hiện chạy cùng ứng dụng đa mô hình;
container trên máy chủ GPU độc lập vẫn cần nghiệm thu trước khi dùng.

Nếu tensor vision hoặc logits thô chứa NaN/Inf, suy luận dừng và API live trả
HTTP 503 với thông báo lỗi số học tiếng Việt, không trả đáp án. Hãy thử ảnh
khác; nếu lỗi tiếp diễn, kiểm tra phiên GPU và báo người vận hành. Ảnh tạm
được xóa và khóa yêu cầu được giải phóng. Chẩn đoán trên T4 đã tái hiện lỗi
ở FP16; profile FP32 qua bộ kiểm kỹ thuật mô tả bên dưới. Cơ chế chặn vẫn
được giữ vì bộ kiểm chưa bao phủ mọi ảnh. Prediction và kết quả benchmark
cũ giữ nguyên, không sinh lại hoặc sửa điểm.

## Local: xem kết quả đã lưu

```powershell
.venv\Scripts\python.exe -m pip install -e ".[demo]"
.venv\Scripts\python.exe scripts/run_demo.py
```

Mở `http://127.0.0.1:7860`. Máy này dùng cấu hình `configs/demo/m1.yaml`
và ảnh trong `configs/environments/local_full.yaml`, không mount Drive.
Checkout mới cần tải đúng các tệp evidence/ảnh trước, không có trong source ZIP.

Để chuyển máy, dùng bộ tài nguyên đã đóng gói theo
[hướng dẫn triển khai](deployment.md#1-chuẩn-bị-tài-nguyên). Bộ này chỉ có
adapter, hồ sơ validation và 12 ảnh xem lại; không cần sao chép toàn bộ
dữ liệu train. Cài dependency một lần rồi chạy replay trên CPU; chế độ
này không tải backbone và không cần mount Drive.

- 12 câu lấy theo ID tăng dần, một câu mỗi ảnh từ validation; không lọc theo
  đúng/sai hoặc chất lượng đầu ra. Không dùng test.
- Kiểm đủ 1.407 prediction với manifest/annotation, rồi kiểm hash từng ảnh ví dụ.
  Prediction/manifest/annotation phải khớp hash trong selection M1 đã đóng băng.
- Đáp án, giải thích, đầu ra gốc và thời gian đều của lần suy luận đã lưu.
  Giao diện ghi rõ **xem lại**, không nhận ảnh mới ở chế độ này.
- Không gọi replay là kiểm GPU hoặc đánh giá mô hình mới. Không tính điểm từ
  các ví dụ demo. Người xem vẫn phải đọc ảnh để nhận ra câu trả lời sai.

## GPU: hỏi ảnh mới

Lượt [chẩn đoán ngày 18/11](../artifacts/inference_stability/20261117_182601_fb1d6a9f/README.md)
tái hiện lỗi FP16. Sau đó [nghiệm thu web FP32](../artifacts/demo_acceptance_20261118/README.md)
qua 32 ảnh validation, nạp lại mô hình và thử ba ảnh trên giao diện.
Ảnh lỗi số học trả lời được; dừng/nạp lại backend giữ ảnh và câu hỏi.
FP32 được chọn tường minh cho lượt web này, không đổi mặc định benchmark.

Trên runtime CUDA đã có môi trường suy luận và adapter, cài thêm `[demo]`.
Tạo một YAML riêng theo `configs/demo/m1.yaml`, trỏ tới **evidence đã ghim**
trên kho dữ liệu của runtime. Không sửa `src` hoặc chép đường dẫn Drive vào mã.
Có thể dùng `${VQA_PROJECT_ROOT}` trong YAML; biến phải được đặt thật.

```bash
python scripts/run_demo.py --mode live --config /path/to/demo.yaml \
  --adapter /path/to/checkpoint-3683
```

CLI kiểm hash adapter với selection và manifest validation, tải đúng revision
Qwen, rồi đối chiếu prompt, generation và kiểu tính toán với lần đánh giá M1. Chỉ tải model
khi CUDA có sẵn; không tự chuyển sang CPU hoặc offload CPU/disk khi thiếu VRAM.
Ảnh tải lên được chuẩn hóa RGB vào thư mục tạm và xóa sau suy luận; không lưu
vào Git, dataset hoặc log. Luồng demo không tự tạo nhãn hoặc cặp preference.

Khi kiểm cấu hình triển khai FP32, chọn rõ profile:

```bash
python scripts/run_demo.py --mode live --config /path/to/demo.yaml \
  --adapter /path/to/checkpoint-3683 \
  --loading-profile configs/inference/diagnostic_fp32.yaml
```

Không truyền cờ này thì vẫn dùng precision của validation. Dù chọn profile
riêng, adapter, revision, prompt, độ phân giải, cách sinh và tokenizer vẫn
phải khớp hồ sơ đã khóa. `/api/info` ghi `inference_protocol` thực tế và
`loading_profile_matches_validation`; không sửa manifest để làm hai profile giống nhau.
Không đổi benchmark hoặc tính lại điểm từ đầu ra của web.

`scripts/check_demo_live.py` nhận cùng cờ `--loading-profile` và
`--case-count` (1–64, mặc định 3). Các ca là những ảnh validation khác nhau
được chọn theo thứ tự ID, sau khi loại gallery. Plan khóa cả profile và
checksum trước khi chạy. Nạp lại cho đầu ra khác thì lượt kiểm thất bại,
giữ kết quả và lỗi trong thư mục run. Kiểm API không thay chấm chất lượng.

Mặc định chỉ nghe localhost. Để truy cập cloud từ máy khác cần đường chuyển
tiếp **HTTPS** có xác thực; không công khai cổng bằng HTTP. CLI chặn host ngoài
loopback nếu thiếu `VQA_DEMO_USER` và `VQA_DEMO_PASSWORD`. Không ghi mật khẩu
vào code, YAML hoặc source ZIP. Notebook 07 dùng proxy riêng; link dùng thử
được bật riêng trong notebook 13. Giữ riêng bản notebook có output mật khẩu.
Chỉ một worker để không nạp hai model và không train song song với demo.

## Link dùng thử miễn phí bằng Colab

Mở [notebook 13](../notebooks/13_share_demo.ipynb), chọn T4 và điền tên
source release cùng SHA-256 từ bản đã kiểm. Chạy lần lượt năm ô bên dưới
hướng dẫn. Đặt `SHARE_LINK = True` để mở link gửi người thử.

Các bước gồm kết nối Drive, khôi phục source và venv, nạp M1 FP32,
kiểm một ảnh rồi mở đường chuyển tiếp HTTPS qua Cloudflare. Bộ kiểm
đối chiếu đúng identity và precision trước khi báo web sẵn sàng.
Client chia sẻ lấy từ release chính thức đã ghim SHA-256; không đóng
gói binary này vào source hoặc sửa các source release lịch sử.

Người thử chỉ cần link, tên đăng nhập và mật khẩu demo. Họ không cần
quyền Drive hoặc Colab. Dịch vụ chỉ nhận ảnh/câu hỏi qua API web; không
có chức năng duyệt thư mục dự án. Giữ runtime hoạt động khi có người
thử; ngắt runtime thì web dừng, phiên mới tạo link và mật khẩu mới.
Đây là link tạm theo phiên, không phải dịch vụ hoạt động liên tục.

Nếu đường chuyển tiếp bị dừng nhưng backend còn chạy, chạy lại ô cuối.
Mỗi lần kết nối có thư mục riêng trong `demo_runs/<run>/share_tunnels/`;
client bị lỗi sẽ được dừng, giữ receipt và log, không dừng backend hoặc
ghi đè lượt cũ. Backend đang chạy thì không cần nạp lại mô hình.

## Kiểm kỹ thuật trên Colab

Dùng `notebooks/06_demo_live.ipynb`, không thêm ô vào 04/05. Notebook khôi
phục source đã kiểm và tạo venv `demo` riêng. Đường dẫn mẫu nằm trong
`configs/demo/m1_colab.example.yaml` và `configs/environments/demo_colab.example.yaml`.
Các tệp evidence/checkpoint vẫn phải có thật, đúng hash; mẫu không tự tạo dữ liệu thiếu.

`scripts/check_demo_live.py --inspect` kiểm selection, adapter, prediction và ảnh,
chọn ba ảnh validation ngoài gallery theo ID tăng dần. Không nạp GPU, không ghi file.
Lượt chạy thật yêu cầu hash của bản inspect và thư mục output chưa tồn tại.
API nhận ba ảnh, kiểm câu hỏi rỗng/ảnh hỏng/yêu cầu đồng thời, giải phóng model,
rồi nạp lại và chạy lại câu đầu. Không mở cổng mạng hoặc tạo liên kết công khai.

Kết quả nằm trong `demo_runs/<run>/report.json` và `results.jsonl`; mỗi câu được
ghi ngay sau khi xử lý. Lỗi có report riêng, không ghi đè lượt cũ. Báo cáo lưu
identity, ảnh/câu, output gốc, thời gian và VRAM. `technical_passed` không có
nghĩa là đáp án đúng; `model_quality_reviewed` và `browser_ui_reviewed` vẫn là false.
Test fixture ở local không phải bằng chứng suy luận GPU.

Lượt `m1_live_20261024_01` đã qua trên T4: ba ảnh validation ngoài gallery,
một lần nạp lại cho output trùng, VRAM cực đại 5,359 GiB. Bản notebook có
output, report và nhật ký đối chiếu ở
`artifacts/demo_live_20261024/m1_live_20261024_01/`.
Đây chưa phải kiểm giao diện live với ảnh tải lên ngoài dữ liệu.

## Mở web trên GPU Colab

`notebooks/07_demo_web.ipynb` chỉ khởi chạy web, tách khỏi notebook 06 đã
lưu kết quả kiểm. Điền release/checksum đã kiểm, chọn T4 và chạy từ trên
xuống. Sau khi đối chiếu đường dẫn M1, bật `RUN_WEB`. Không cần giải nén
bộ ảnh hoặc chạy lại validation.

Trong notebook 07, web nghe trên loopback của runtime và lấy đúng HTTPS origin từ
`google.colab.kernel.proxyPort` rồi mở giao diện bằng
`serve_kernel_port_as_iframe`. Không dùng ngrok, cổng công khai hoặc wildcard
origin. Chỉ origin của phiên và hai trang cha Colab xác định được phép;
các bảo vệ mặc định của web local không thay đổi.

Trên giao diện: chọn JPEG/PNG tối đa 6 MB, nhập câu hỏi rồi bấm Gửi câu hỏi.
Đổi ảnh/câu hỏi sẽ xóa kết quả cũ. Ảnh chỉ dùng tạm trong lượt suy luận,
không ghi vào dataset hoặc nhật ký. Mất phiên hoặc phản hồi không phải
JSON được báo rõ; timeout trình duyệt không cưỡng bức dừng model.

Khi mất kết nối hoặc hết phiên proxy, web hiện **Chưa kết nối** và nút
**Kiểm tra lại**. Sau khi khôi phục phiên Colab, bấm nút này để tiếp tục
với ảnh và câu hỏi đang có. Lỗi suy luận 503 vẫn hiện riêng; timeout khi
đọc phản hồi giữ thông báo quá thời gian chờ.

`demo_runs/<WEB_RUN>/` giữ `server.log` và `receipt.json` về nguồn, model,
hash adapter và trạng thái khởi động. Không lưu URL proxy hoặc ảnh tải lên.
Cổng đang dùng, danh tính khác M1 hoặc quá hạn khởi động đều bị chặn;
lỗi chỉ dừng process do notebook vừa tạo. Ô cuối dừng web khi dùng xong.

Đây là web tương tác trong phiên Colab, không phải website hosted hoạt động
24/7. Google đã đánh dấu cách mở proxy trong cửa sổ riêng là không ổn định;
không thay cài đặt cookie/bảo mật để ép nó hoạt động. Muốn URL độc lập ổn
định cần GPU backend và phương án triển khai riêng.
Tham khảo [mã nguồn Colab](https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py).

Ngày 24/10 đã tải ba ảnh validation ngoài gallery qua web và nhận đầu ra
M1 thật trên T4 (2,50–5,76 giây/lượt). Trong phiên này bộ chọn tệp trong
iframe không nhận điều khiển; mở đúng URL proxy của cùng runtime ở tab
riêng thì hoạt động. Không sửa cài đặt bảo mật để mở proxy. Bằng chứng và
giới hạn ở `artifacts/demo_web_20261024/`; chưa kiểm ảnh ngoài dữ liệu hoặc
coi những ví dụ này là đánh giá chất lượng.

Ngày 27/10 đã nghiệm thu giao diện mới trên T4, run `m1_web_20261027_01`.
Revision và hash adapter từ backend khớp M1-3683. Ba ảnh mẫu scikit-image
không trùng SHA-256 với kho 28.180 ảnh: mèo → “mèo” (6,21 s), vật kim loại
cạnh cốc → “thìa” (2,69 s), vật trắng ở giữa ảnh → “tên lửa” (2,88 s).
Đổi ảnh xóa kết quả cũ; sao chép, phóng ảnh, hướng dẫn, lịch sử và bố cục
390px đã kiểm trên web thật. Sau reload, ảnh/lịch sử tạm được xóa, backend
kết nối lại; gửi bằng Ctrl+Enter trả cùng output tên lửa trong 2,90 s.

Đây là kiểm chức năng trên ba ví dụ được chọn trước suy luận, không phải
benchmark độ chính xác hoặc bằng chứng ảnh chưa có trong pretraining.
Giải thích ca thìa còn lặp đáp án, ca tên lửa mô tả hình dạng thô; giữ nguyên
output. Tại mốc 27/10, chấm theo ảnh và bảng test cuối còn lại. Notebook có output,
ảnh desktop/mobile và metadata ở `artifacts/demo_acceptance_20261027/`;
nguồn ảnh: [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data).

## Nghiệm thu phục hồi ngày 7/11/2026

Bản web M1-3683 đã chạy lại trên T4 với ba ảnh validation chọn trước suy
luận. Revision và hash adapter khớp hồ sơ M1; giữ nguyên output gốc.

| Ca | Đáp án | Thời gian |
|---|---|---:|
| Con vật trong ảnh | bò | 7,09 giây |
| Hoạt động trong ảnh | lướt sóng | 3,74 giây |
| Câu hỏi có/không | không | 3,81 giây |

Khi ngắt mạng riêng tab rồi kết nối lại, ảnh và câu hỏi vẫn được giữ; lần
gửi tiếp trả cùng output trong 3,31 giây. Sau khi dừng backend và nạp lại
M1, gửi tiếp trả cùng output trong 5,45 giây. Bộ chọn tệp trong iframe
không nhận điều khiển; tab proxy riêng của cùng runtime hoạt động.

Source `source_20261107_142151_785687` và gói `demo_acceptance_20261107.zip`
đã được upload rồi tải lại kiểm SHA-256 ngày 7/11.
[Gói minh chứng trên Drive](https://drive.google.com/drive/u/6/folders/1bV6z-WuyRiHjWYC7d3kI7W-A9-49c6GL).
Đây là kiểm chức năng trên ba ca, không phải benchmark độ chính xác. Bảng
test tự động đã hoàn tất; chấm độc lập theo ảnh vẫn còn lại. Lần xác minh
Drive này không chứng minh trạng thái runtime hoặc file remote hiện tại.

## Kiểm nghiệm thu cuối

Lượt ngày 14/11 dùng M1-3683 trên T4 với source
`source_20261112_035727_962769`. Ba ca ảnh có thời gian từ 2,73 đến
6,38 giây. Sau khi khởi động lại backend, gửi lại câu hỏi về tên lửa
trả cùng đầu ra trong 4,73 giây. [Notebook, log và ảnh nghiệm thu](../artifacts/demo_acceptance_20261114/README.md).

### Thao tác giao diện

Ảnh và khu vực hỏi–đáp nằm cạnh nhau trên desktop, xếp dọc trên điện thoại.
Có thể chọn, kéo-thả hoặc dán JPEG/PNG; ảnh chỉ gửi khi đặt câu hỏi. Nút
phóng to mở ảnh gốc để đối chiếu. Gợi ý câu hỏi chỉ điền ô nhập, Ctrl+Enter
mới gửi. Trạng thái chờ không báo phần trăm hoặc thời gian hoàn thành giả.

Nút sao chép lấy đúng đáp án và giải thích hiện tại. Sáu câu hỏi gần nhất
của cùng ảnh chỉ giữ trong RAM, xóa khi đổi ảnh hoặc tải lại trang. Chọn lại
câu cũ hiển thị nhãn xem lại/lần chạy gốc, không gọi GPU. Thông tin revision
và output nguyên văn nằm trong mục thu gọn. Không dùng giao diện để sửa
output, tạo nhãn hoặc suy ra độ tin cậy của mô hình.

### Kiểm tra

- Local: kiểm giao diện thật, chuyển ví dụ đúng ảnh/câu hỏi/đầu ra, không gán
  kết quả ví dụ cũ cho ảnh mới; không cho gọi `/api/predict` trong replay.
- Backend: câu hỏi rỗng/quá dài, JPEG/PNG hỏng/quá lớn, đường dẫn ví dụ lạ,
  output sai format, lỗi backend, đồng thời hai yêu cầu và timeout.
- Mỗi GPU xử lý một yêu cầu; yêu cầu thứ hai báo bận. HTTP chờ tối đa 90 giây.
  Timeout **không dừng cưỡng bức** CUDA: worker giữ khóa đến khi sinh xong,
  tránh tạo lượt chạy chồng nhau. Không tự sửa output sai format.
- Cần chạy thật trên GPU: ít nhất ba ảnh/câu mới, kiểm identity/prompt, nạp lại
  model, lỗi phiên runtime và thời gian/VRAM. Lưu ảnh màn hình và metadata;
  chưa có bằng chứng này thì demo live **chưa nghiệm thu**.
- Luồng FastAPI giữ M1 để tương thích notebook đã chạy. Ứng dụng Gradio
  trong `app/space` cho chọn M0–M4 từ registry đã khóa; các mô hình dùng
  chung backbone và lần lượt đổi adapter. Xem [triển khai](deployment.md).

Luồng M1 cũ dùng FastAPI; giao diện HTML/CSS/JS trong `app/static`, service ở
`src/vqa_explanation/demo`. Phần upload/ảnh và timeout có giới hạn riêng;
không thay mã export/evaluation hoặc dữ liệu đã train. Tham khảo tài liệu
[kiểm thử](https://fastapi.tiangolo.com/tutorial/testing/) và
[HTTP Basic Auth](https://fastapi.tiangolo.com/advanced/security/http-basic-auth/).

## Giao diện chung M0–M4

Ứng dụng Gradio dùng hai vùng: hỏi đáp ở bên trái, ảnh và đối chiếu ở bên
phải. Thanh trên mở Hỏi ảnh, Kết quả nghiên cứu và Về dự án. M1 là lựa
chọn mặc định; danh sách mô hình vẫn cho chọn M0–M4 khi có GPU.

- **Chọn ảnh:** dùng nút Chọn ảnh hoặc đính kèm tại ô hỏi. Ảnh mới hiện ở
  vùng xem trước và chỉ được suy luận khi gửi câu hỏi. Đổi ảnh vẫn giữ câu
  đang soạn; ảnh của lượt đã trả lời chưa bị thay trong hồ sơ.
- **Hỏi tiếp:** không cần tải lại ảnh. Mỗi câu hỏi được xử lý riêng; lịch sử
  chưa được dùng làm ngữ cảnh sinh. Phiên mới bỏ ảnh đang chọn; Phiên gần
  đây mở lại ảnh và các lượt trả lời trong phiên trình duyệt.
- **So sánh:** chọn So sánh câu trả lời, chọn mô hình rồi chạy trên đúng ảnh
  và câu hỏi vừa trả lời. Khi đang chọn một ảnh mới chưa gửi, phần đối
  chiếu bị khóa để tránh nhầm với ảnh cũ.
- **Lưu kết quả:** tải bản HTML có ảnh của lượt gần nhất, đáp án, giải thích
  và các lần đối chiếu; hoặc tải JSON giữ payload gốc. Tệp không chứa đường
  dẫn ảnh cục bộ hay bản nháp chưa gửi. Với hội thoại đã đổi ảnh, dùng hash
  của từng lượt để phân biệt; bản đọc chỉ đính kèm ảnh của lượt gần nhất.

Ba ví dụ mở đầu lấy từ hai nhóm kết quả đã kiểm. Ví dụ ghi rõ Kết quả đã
lưu và chỉ cho chọn mô hình có trong nhóm. Ảnh mẫu không được tự dùng cho
suy luận ảnh mới. Nếu chưa có GPU, phần gửi ảnh bị khóa nhưng ví dụ, đối
chiếu kết quả đã lưu và tải kết quả vẫn hoạt động.

Lịch sử giữ trong phiên, tối đa tám cuộc với 20 lượt mỗi cuộc. Trong lúc
xử lý, ô nhập, đổi ảnh và mô hình tạm khóa; lỗi giữ lại câu hỏi/ảnh để thử
lại. Đầu ra gốc nằm trong Thông tin phiên và đầu ra gốc. Không ghi đè hoặc
biên tập phản hồi mô hình.

Chạy giao diện local bằng môi trường đã cài `requirements-workspace.txt`
(Gradio 6.9.0). Dùng `--results-only` để xem kết quả trên CPU; thư mục so
sánh phải là gói đã qua kiểm SHA-256:

```powershell
python app/space/app.py --results-only --comparison-dir DUONG_DAN_GOI_SO_SANH --port 17870
```

Bộ kết quả được đọc từ thư mục đã kiểm hoặc `comparison.json` trong gói
Space. Trang tĩnh và mục kết quả dùng chung HTML/JS, không nhúng iframe.

Endpoint `/compare` giữ tương thích với client cũ; `/chat` dùng trạng thái
phiên để hiển thị hội thoại. Không đưa lịch sử chat vào prompt benchmark.

Đây là luồng riêng với FastAPI M1 ở trên. Các nghiệm thu T4 cũ chỉ áp dụng
cho phiên và source được ghi ở từng mốc; không tự chứng minh bản Gradio mới
đã qua kiểm giao diện hoặc suy luận trên hosting.

`/compare_current` đối chiếu lượt vừa trả lời: cùng câu hỏi, SHA-256 ảnh và
đúng danh sách mô hình. Một phiên có thể đổi hội thoại trong khi GPU bận;
phản hồi đến muộn không ghi sang hội thoại khác. Các lỗi được giữ riêng
trong chi tiết và không trở thành đáp án. `/health` báo chế độ và registry,
không tự chứng minh chất lượng mô hình hoặc suy luận GPU đã qua.

## Khởi động lại và cấu hình ngôn ngữ

Notebook 14 dùng gói demo tự chứa source và `deployment.json`. Điền đúng
đường dẫn ZIP và SHA-256 trước khi kết nối Drive; hoặc chọn tệp đã upload
trong `/content` để dùng trực tiếp. Bộ cài chỉ chạy một lượt gồm requirements
Colab, workspace và gói demo. Gói dùng `gradio==6.9.0`; `spaces` nhận các bản
từ 0.52.1 đến 0.53.0 để tương thích bản do Hugging Face cài trong image.

`start_workspace` kiểm cổng trước khi mở process, đặt URL HTTPS Colab qua
`GRADIO_ROOT_PATH`, chờ `/health` khớp registry rồi lưu `receipt.json` và
`server.log` ngoài source. `gpu_answer_verified=false` cho đến khi thực sự
kiểm câu trả lời. Tiến trình lỗi hoặc hết thời gian chờ được dừng riêng;
không gọi lại toàn notebook để cố mở thêm một bản mô hình.

CLI có `--colab-origin URL` cho proxy riêng và `--decoding-profile original`
để dùng giải mã gốc. Registry demo mặc định `latin_script_v1`: loại token
chứa chữ ngoài hệ Latin hoặc mảnh UTF-8 chưa hoàn chỉnh ngay khi sinh;
giữ token tiếng Việt, dấu câu, số và token đặc biệt. Không xóa ký tự hay
dịch lại câu đã sinh. Profile, số token bị giới hạn và SHA-256 danh sách
nằm trong metadata. Chỉ áp dụng sau bước đối chiếu protocol M1 gốc.

Pilot trên 12 ảnh validation (60 đầu ra/profile) ngày 29/11 có 4 đầu ra
ngoài Latin ở cấu hình gốc và 0 ở cấu hình mới. Cả hai có 60/60 đúng định
dạng, 45/60 đáp án khớp chuỗi tham chiếu. Chỉ dẫn tiếng Việt mạnh hơn đã
bị loại vì không giảm lỗi ký tự và làm số khớp chuỗi giảm còn 43/60.
Đây là kiểm kỹ thuật trên mẫu nhỏ, có một ca lỗi đã biết; không thay bảng
benchmark, nhãn độc lập hoặc chứng minh giải thích đúng theo ảnh. M0 vẫn
có thể dùng từ tiếng Anh. Đầu ra ví dụ đã lưu giữ nguyên phiên bản cũ.


## Kết quả có lỗi ký tự

Ô đáp án và giải thích đánh dấu riêng phần có chữ ngoài hệ Latin hoặc ký tự
thay thế. Lịch sử hội thoại và trang so sánh áp dụng cùng cách trình bày;
phần hợp lệ vẫn hiển thị nguyên văn. Mở chi tiết để xem đầu ra gốc. Không
dịch lại câu, xóa ký tự trong prediction, chọn lại mẫu hoặc tính lại chỉ số.

Cấu hình sinh demo vẫn là `latin_script_v1`. Kiểm ký tự không xác nhận câu
trả lời đúng hoặc hoàn toàn bằng tiếng Việt; từ tiếng Anh và thuật ngữ kỹ
thuật viết bằng chữ Latin vẫn có thể xuất hiện. Bộ kết quả nghiên cứu đã
lưu giữ nguyên phiên bản và checksum, kể cả các ca có lỗi.

Trong lịch sử, ảnh thu nhỏ nằm tại lượt đính kèm để phân biệt khi đổi ảnh.
Khung ảnh lớn luôn hiển thị ảnh đang chọn. Ví dụ đã lưu không cung cấp ảnh
thu nhỏ cho suy luận; cần tải ảnh từ máy để gửi một câu hỏi mới.
