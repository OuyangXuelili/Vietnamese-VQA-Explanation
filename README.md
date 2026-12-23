# Vietnamese VQA Explanation

Mã nguồn đề tài **Nghiên cứu cải thiện chất lượng lời giải thích trong hỏi
đáp hình ảnh tiếng Việt**. Đầu vào là ảnh và câu hỏi tiếng Việt; đầu ra gồm
đáp án và lời giải thích. Backbone là Qwen2.5-VL-3B-Instruct, dữ liệu ViVQA-X.

[Mô tả và kết quả](docs/project_description.md) ·
[Thiết kế nghiên cứu](docs/research_plan.md) ·
[Lệnh chạy](scripts/README.md) · [Cấu hình](configs/README.md)

## Chạy nhanh

- Hỏi ảnh mới với M0–M4: [mở notebook demo trên Colab](https://colab.research.google.com/github/OuyangXuelili/Vietnamese-VQA-Explanation/blob/main/notebooks/15_demo_react.ipynb),
  chọn GPU T4, bấm **Chạy tất cả**, rồi mở liên kết ở ô cuối. Notebook tự tải web và
  adapter từ GitHub Release; không cần clone repo, quyền Drive hay train lại.
- Chỉ xem kết quả đã lưu: [trang Hugging Face](https://huggingface.co/spaces/Ouyangxuelili/vietnamese-vqa-explanation),
  không cần GPU.

## Kết quả hiện có

M1 đã học một epoch / 3.683 update trên 29.459 câu train. M2/M3 học thêm
từ cùng M1 trên 1.000 cặp, ba epoch / 375 update với ba seed 42, 43, 44.
Validation và test tự động đã hoàn tất. Chấm độc lập theo ảnh còn thiếu.

| Nhánh | Thiết lập | EM | Token F1 | ROUGE-L | BERTScore |
|---|---|---:|---:|---:|---:|
| M0 | Model gốc | 41,36 | 53,16 | 27,74 | 75,92 |
| M1 | SFT trên ViVQA-X | 70,17 | 75,21 | 44,52 | 82,48 |
| M2 | Từ M1, SFT trên chosen | 70,33 | 75,36 | 30,42 | 76,58 |
| M3 | Từ M1, DPO trên chosen/rejected | 67,72 | 73,11 | 35,47 | 79,17 |

Test gồm 1.968 câu / 1.921 ảnh; chỉ số nhân 100. M2/M3 là trung bình ba
seed từ cùng M1. M3 hơn M2 về tương đồng văn bản nhưng giảm 2,61 điểm EM
và vẫn dưới M1 về tương đồng giải thích. Chưa kết luận cải thiện hỗ trợ từ ảnh.
Xem [giao thức](docs/experiment_protocol.md),
[chấm theo ảnh](docs/human_evaluation.md) và [lỗi ngôn ngữ](docs/language_errors.md).

Bộ preference gồm 992 rejected tổng hợp và tám output M1 nguyên văn;
phép kiểm text-only đạt 62,55%. Cách tạo và các giới hạn ở
[giao thức cặp ưu tiên](docs/preference_annotation.md).

M4 bổ sung NLL trên token đáp án vào DPO, mới đánh giá validation seed 42.
So với M3 trên 1.407 câu, BERTScore tăng 0,53 điểm; EM chênh −0,07 điểm
phần trăm, CI 95% [−1,85; +1,63]. [Thiết kế và bảng M4](docs/answer_preservation.md).

## Tổ chức mã nguồn

```text
src/vqa_explanation/    dữ liệu, training, inference, evaluation, demo, utils
scripts/               lệnh chạy và mục lục
configs/               model, dữ liệu, thuật toán, môi trường, study
notebooks/             template 04–12; archive giữ notebook lịch sử
app/                   giao diện demo và trình xem validation
tests/                 unit, integration, frontend
docs/, reports/        hướng dẫn, bản thảo, bảng, hình và slide
data/, runs/, artifacts/ dữ liệu, checkpoint và bằng chứng ngoài Git
```

Logic dùng lại nằm trong `src/`; notebook điều phối và hiển thị kết quả.
[Mục lục notebook](notebooks/README.md) phân biệt train, đánh giá và demo.
Các bản đã chạy giữ nguyên output, gồm
[M1 có output](https://colab.research.google.com/drive/13Abjl7kJyDKzbxyYsCetJ540OzdK2P_E).
Template mới không thay thế hồ sơ thực thi. Xem thêm
[artifacts](artifacts/README.md) và [quy trình review](docs/code_review.md).

## Local

Dùng Python 3.10+ và môi trường riêng. Bộ kiểm đầy đủ cần Torch/Torchvision
CPU, các nhóm verification/demo/report và Node 22:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev,verification,demo,report]"
node --version
.\.venv\Scripts\python.exe scripts/check_project.py --source-only
```

Checkout Git/source ZIP dùng `--source-only` vì không có hồ sơ chạy ngoài
Git. Máy có đủ lịch sử bỏ cờ này để kiểm cả nhóm historical. Cả hai chế độ
đều từ chối skip; gate không huấn luyện Qwen trên CPU.

Máy hiện tại đã có annotation và 28.180 ảnh tham chiếu. Dùng
`configs/environments/local_full.yaml` cho dữ liệu đầy đủ, `local.yaml` cho
smoke 500 ảnh. Checkout mới xem [dữ liệu](docs/data_protocol.md) và
[local/cloud](docs/local_cloud.md); không tải lại dữ liệu đã kiểm.

## Chạy và tái lập

| Nhu cầu | Hướng dẫn |
|---|---|
| Chọn lệnh/config đúng | [scripts](scripts/README.md), [configs](configs/README.md) |
| Tái lập M1 | [SFT đầy đủ](docs/sft_full.md) |
| Train/resume M2/M3 | [Preference training](docs/preference_training.md) |
| Xem prediction và phân tích lỗi | [Validation](docs/validation_analysis.md) |
| Hỏi ảnh mới trên GPU hoặc replay local | [Demo](docs/demo.md) |
| Hỏi ảnh mới và so sánh M0–M4 trong giao diện React | [Chạy demo trên Colab](web/README.md#demo-react-trên-colab) |
| Xem so sánh M0–M4 và xuất trang kết quả miễn phí | [Trang đã triển khai](https://huggingface.co/spaces/Ouyangxuelili/vietnamese-vqa-explanation), [cách đóng gói](docs/deployment.md#dùng-thử-miễn-phí-trước) |
| Chuyển web sang máy chủ GPU | [Triển khai](docs/deployment.md) |
| Kiểm và bàn giao một đợt sửa | [Harness](docs/harness.md) |

Web M1 FP32 đã kiểm trên T4 ngày 18/11: 32 ảnh validation ngoài gallery,
thời gian trung vị 3,52 giây, p95 4,42 giây và VRAM đỉnh 6,63 GiB; ba ảnh
đã thử qua giao diện, gồm phục hồi sau khi dừng/nạp backend. FP16 tái hiện
NaN/Inf trên ảnh hồi quy; profile FP32 đã trả lời được ảnh đó. Trọng số vẫn
NF4 4-bit. [Minh chứng và phạm vi](artifacts/demo_acceptance_20261118/README.md).
Replay đọc kết quả đã lưu; live nhận ảnh mới và cần GPU. Web Colab phụ thuộc
runtime; máy chủ GPU độc lập chưa nghiệm thu. Bộ kiểm kỹ thuật không thay
benchmark chất lượng.

Git giữ source/config/test. Dataset, checkpoint và prediction được quản lý
riêng trên Drive; `/content` của Colab là ổ tạm. Source release có manifest
và checksum, không chứa ảnh, trọng số hoặc credentials. Notebook có output
là bằng chứng lịch sử riêng, không bị ghi đè khi cập nhật template.

Bản rà phụ trợ có đủ 800 đầu ra trên 200 ảnh để kiểm lại; hai lượt đánh giá
độc lập đã hoàn tất. Báo cáo chính được duy trì trên Google Docs của nhóm; slide
bảo vệ được làm lại theo bản báo cáo này. Phần còn lại là thẩm định độc lập bộ
cặp ưu tiên và nghiệm thu máy chủ GPU nếu cần dịch vụ thường xuyên.
[Kế hoạch](docs/research_plan.md) ghi phạm vi và điều kiện mở thí nghiệm tiếp theo.


## Giao diện web riêng

Bản này có thêm frontend Next.js/React trong `web/`, kết nối API Python dùng chung
dịch vụ M0–M4. Hỏi đáp, ảnh, đối chiếu và kết quả nghiên cứu nằm trong một giao diện.
Xem [hướng dẫn chạy và cấu trúc frontend](web/README.md). Các notebook và giao diện
Gradio hiện có tiếp tục được giữ để tái lập những lần chạy trước.
