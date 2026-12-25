# Các lệnh chạy

Chạy từ thư mục repo bằng Python của môi trường đã cài. Local dùng
`.venv\Scripts\python.exe`; Colab dùng môi trường của notebook.
`--help` đọc tham số. Cột CPU/CUDA gồm cả chế độ kiểm đầu vào trên CPU
và chế độ thực thi cần CUDA; xem `--help` trước khi chọn mode.

## Chọn đúng luồng

| Việc cần làm | Lệnh chính | Hướng dẫn |
|---|---|---|
| Chuẩn bị dữ liệu trên máy mới | [prepare_vivqax.py](prepare_vivqax.py), [audit_dataset.py](audit_dataset.py) | [Giao thức dữ liệu](../docs/data_protocol.md) |
| Tái lập M1 | [train_sft_full.py](train_sft_full.py) | [SFT đầy đủ](../docs/sft_full.md) |
| Train/resume M2, M3, M4 | [launch_preference_training.py](launch_preference_training.py) | [Notebook 04/09](../notebooks/README.md), [study/config](../configs/README.md) |
| Xuất validation hoặc test | [run_study_validation.py](run_study_validation.py), [run_study_test.py](run_study_test.py) | [Notebook 05/08/10](../notebooks/README.md) |
| Tính BERTScore validation | [run_study_semantic.py](run_study_semantic.py) | [Notebook 05/10](../notebooks/README.md) |
| Đối chứng 30 cặp mới | [run_contrast_study.py](run_contrast_study.py) | [Notebook 11](../notebooks/11_evaluate_contrast_pairs.ipynb) |
| Hỏi ảnh mới hoặc replay | [run_demo.py](run_demo.py) | [Notebook 07](../notebooks/07_demo_web.ipynb), [demo](../docs/demo.md) |
| Kiểm và bàn giao source | [check_project.py](check_project.py), [package_source.py](package_source.py) | [Harness](../docs/harness.md), [local/cloud](../docs/local_cloud.md) |

Notebook giữ thứ tự thực hiện. Logic dữ liệu, huấn luyện, suy luận và
đánh giá ở `src/vqa_explanation/`. Script là điểm gọi từ terminal hoặc
notebook. Nhiều lệnh bên dưới phục vụ chuẩn bị và phục hồi hồ sơ đã có.

Tiếp tục một run bằng source và launch record đã ghim cho chính run đó.
Code hiện hành có thể khác checksum của run cũ dù chỉ được tổ chức lại.
Không sửa manifest hoặc bỏ kiểm checksum để dùng source mới cho run đang dở.

## Lệnh chính

| Lệnh | Công việc | Máy |
|---|---|---|
| [check_project.py](check_project.py) | Ruff, test và tùy chọn audit dữ liệu | CPU |
| [task_harness.py](task_harness.py) | Theo dõi một đợt sửa và bằng chứng kiểm | CPU |
| [train_sft_full.py](train_sft_full.py) | Huấn luyện hoặc tiếp tục M1 đầy đủ | CUDA |
| [launch_preference_training.py](launch_preference_training.py) | Inspect/gate/train M2, M3 hoặc M4 từ launch record | CPU/CUDA |
| [run_study_validation.py](run_study_validation.py) | Xuất validation theo study đã chọn | CPU/CUDA |
| [run_study_test.py](run_study_test.py) | Inspect hoặc nối một lượt test đã khóa | CPU/CUDA |
| [run_study_semantic.py](run_study_semantic.py) | Tính BERTScore cho validation đã xuất | CUDA |
| [report_study_validation.py](report_study_validation.py) | Bảng validation, khoảng tin cậy và kiểm nguồn | CPU |
| [report_validation_seeds.py](report_validation_seeds.py) | Tổng hợp ba seed đã kiểm | CPU |
| [report_test.py](report_test.py) | Tiến độ và bảng điểm tám lượt test | CPU |
| [run_contrast_study.py](run_contrast_study.py) | Inspect/run/score/render bộ 30 cặp ảnh | CPU/CUDA |
| [run_demo.py](run_demo.py) | Web xem kết quả hoặc hỏi ảnh mới | CPU/CUDA |
| [package_demo.py](package_demo.py) | Đóng gói hoặc kiểm tài nguyên M1 để chuyển máy | CPU |
| [check_demo_health.py](check_demo_health.py) | Kiểm đăng nhập, chế độ và model của dịch vụ demo | CPU |
| [package_source.py](package_source.py) | Đóng gói source kèm manifest và checksum | CPU |

## Chuẩn bị và kiểm dữ liệu

| Lệnh | Công việc | Máy |
|---|---|---|
| [prepare_vivqax.py](prepare_vivqax.py) | Chuẩn hóa annotation ViVQA-X | CPU |
| [make_image_disjoint_split.py](make_image_disjoint_split.py) | Tạo phiên bản split tách theo ảnh | CPU |
| [audit_dataset.py](audit_dataset.py) | Kiểm annotation, ảnh và trùng split | CPU |
| [download_coco_full.py](download_coco_full.py) | Tải đúng ảnh có trong manifest | CPU |
| [verify_coco_full.py](verify_coco_full.py) | Giải mã ảnh và kiểm checksum | CPU |
| [package_coco_full.py](package_coco_full.py) | Đóng gói bộ ảnh đã kiểm để chuyển sang Colab | CPU |
| [verify_coco_bundle.py](verify_coco_bundle.py) | Kiểm và giải nén gói ảnh được chuyển | CPU |
| [stage_preference_data.py](stage_preference_data.py) | Đóng gói hoặc khôi phục ảnh dùng cho train preference | CPU |
| [restore_preference_bundle.py](restore_preference_bundle.py) | Khôi phục bundle preference theo checksum | CPU |

## Chuẩn bị và duyệt cặp ưu tiên

| Lệnh | Công việc | Máy |
|---|---|---|
| [select_preference_questions.py](select_preference_questions.py) | Chọn pool câu hỏi từ ảnh train | CPU |
| [generate_preference_candidates.py](generate_preference_candidates.py) | Sinh ứng viên M1 từ pool đã khóa | CUDA |
| [package_preference_review.py](package_preference_review.py) | Đóng gói ứng viên và ảnh để duyệt | CPU |
| [prepare_preference_review.py](prepare_preference_review.py) | Tạo trang xem ứng viên | CPU |
| [review_preference_images.py](review_preference_images.py) | Tạo bảng ảnh và nhập quyết định đã duyệt | CPU |
| [attach_preference_drafts.py](attach_preference_drafts.py) | Đính kèm bản nháp vào trang duyệt | CPU |
| [audit_preference_quality.py](audit_preference_quality.py) | Đo độ khó và dấu hiệu học theo văn bản | CPU |
| [audit_preference_review.py](audit_preference_review.py) | Kiểm tính hợp lệ của hồ sơ duyệt | CPU |
| [validate_preferences.py](validate_preferences.py) | Kiểm schema và tính nhất quán cặp | CPU |
| [finalize_preference_review.py](finalize_preference_review.py) | Kiểm rồi xuất/khóa tập cặp đã duyệt | CPU |
| [expand_preferences.py](expand_preferences.py) | Rà hoặc mở rộng pool theo kế hoạch riêng | CPU/CUDA |
| [export_preference_review.py](export_preference_review.py) | Chuyển ghi chú đã duyệt sang JSONL | CPU |

## Phân tích, chấm theo ảnh và kiểm kỹ thuật

| Lệnh | Công việc | Máy |
|---|---|---|
| [analyze_validation.py](analyze_validation.py) | Tạo bảng lỗi và trang xem ba seed | CPU |
| [prepare_validation_review.py](prepare_validation_review.py) | Chuẩn bị mẫu M1 validation cố định | CPU |
| [prepare_rubric_calibration.py](prepare_rubric_calibration.py) | Chuẩn bị luyện chấm và khóa tiêu chí | CPU |
| [check_calibration.py](check_calibration.py) | Kiểm nháp và liệt kê bất đồng sau chấm | CPU |
| [blind_review.py](blind_review.py) | Chuẩn bị gói chấm mù hoặc tổng hợp nhãn | CPU |
| [freeze_evaluation_guidelines.py](freeze_evaluation_guidelines.py) | Ghi nhận hướng dẫn trước test | CPU |
| [prepare_test_plan.py](prepare_test_plan.py) | Kiểm identity và chuẩn bị kế hoạch test | CPU |
| [check_image_dependence.py](check_image_dependence.py) | Đối chứng hoán đổi ảnh validation | CPU/CUDA |
| [check_demo_live.py](check_demo_live.py) | Inspect hoặc nghiệm thu demo với GPU | CPU/CUDA |
| [diagnose_inference.py](diagnose_inference.py) | Kiểm các trường hợp lỗi số đã cố định | CPU/CUDA |
| [compare_runs.py](compare_runs.py) | So sánh các prediction cùng giao thức | CPU |
| [evaluate.py](evaluate.py) | Tính metric từ JSONL, tùy chọn BERTScore | CPU/CUDA |

## Nguồn, môi trường và phục hồi

| Lệnh | Công việc | Máy |
|---|---|---|
| [bootstrap_cloud_source.py](bootstrap_cloud_source.py) | Khôi phục ZIP source theo SHA-256 | CPU |
| [setup_cloud_environment.py](setup_cloud_environment.py) | Tạo môi trường cloud theo profile | CPU |
| [setup_preference_environment.py](setup_preference_environment.py) | Tạo môi trường train preference | CPU |
| [recover_validation.py](recover_validation.py) | Phục hồi snapshot validation sang lượt mới | CPU |
| [relocate_test_run.py](relocate_test_run.py) | Nối test khi đường dẫn lưu trữ đã đổi | CPU |
| [resume_pinned_m1.py](resume_pinned_m1.py) | Tiếp tục M1 bằng source và checkpoint đã ghim | CPU/CUDA |
| [freeze_m1_selection.py](freeze_m1_selection.py) | Ghi nhận checkpoint M1 đã chọn | CPU |
| [evaluate_m1_epoch.py](evaluate_m1_epoch.py) | Đo loss M1 cuối epoch theo giao thức đã ghim | CPU/CUDA |

## Lệnh cấp thấp và công cụ của các giai đoạn trước

| Lệnh | Công việc | Máy |
|---|---|---|
| [train_preference.py](train_preference.py) | Trainer cấp thấp; bắt buộc chọn config và study-config | CPU/CUDA |
| [train_dpo.py](train_dpo.py) | Alias của trainer; bắt buộc chọn config và study-config | CPU/CUDA |
| [run_m0.py](run_m0.py) | Exporter cấp thấp cho M0 hoặc adapter được chỉ định | CUDA |
| [run_pipeline.py](run_pipeline.py) | Điều phối audit/preflight/pilot/M1 theo stage | CPU/CUDA |
| [run_baseline_validation.py](run_baseline_validation.py) | Xuất và so sánh baseline M0/M1 | CPU/CUDA |
| [report_validation.py](report_validation.py) | Bảng và hình M0/M1 validation | CPU |
| [train_sft.py](train_sft.py) | SFT smoke; mặc định tám update | CUDA |
| [download_coco_smoke.py](download_coco_smoke.py) | Tải bộ smoke ban đầu | CPU |
| [profile_sft_tokens.py](profile_sft_tokens.py) | Đo độ dài token từ mẫu train | CPU |
| [pilot_sft_batch.py](pilot_sft_batch.py) | Đo một batch forward/backward | CUDA |
| [benchmark_sft_collator.py](benchmark_sft_collator.py) | Đối chiếu hai cách xử lý ảnh | CPU |
| [rehearse_m1_resume.py](rehearse_m1_resume.py) | Thử ngắt/nối optimizer pilot M1 | CUDA |
| [build_preference_pilot.py](build_preference_pilot.py) | Tạo pilot 100 câu từ bundle cố định | CPU |
| [build_ai_pilot_triage.py](build_ai_pilot_triage.py) | Ghi sàng lọc pilot theo ảnh | CPU |
| [summarize_preference_pilot.py](summarize_preference_pilot.py) | Tổng hợp tiến độ và tỷ lệ giữ cặp pilot | CPU |

## Chọn cấu hình train

`launch_preference_training.py` đọc launch record với `--launch-record`,
`--project-dir` và `--arm`. Mode mặc định là inspect. Các seed và nhánh
dùng cấu hình ghi trong record.

`train_preference.py` và `train_dpo.py` là điểm gọi cấp thấp.
Cả hai yêu cầu `--config` và `--study-config` khi kiểm so sánh hoặc train.
Lệnh đọc hash adapter bằng `--inspect-adapter` chạy riêng trên CPU.

Ví dụ kiểm cặp cấu hình nghiên cứu chính trên CPU:

```powershell
.\.venv\Scripts\python.exe scripts/train_preference.py --config configs/training/dpo_full.yaml --study-config configs/experiments/preference_study_v2.yaml --check-comparison
```

`configs/training/dpo.yaml`, `sft_chosen.yaml` và
`configs/experiments/study_budget_v2.yaml` thuộc thử nghiệm 186 cặp.
Bộ chính 1.000 cặp, các seed bổ sung, đối chứng LR và M4 có cấu hình riêng
trong [mục lục configs](../configs/README.md).

## Hồ sơ chạy

Output, checkpoint, notebook đã chạy và source release được tìm qua
[mục lục artifacts](../artifacts/README.md) và
[hướng dẫn tái lập](../docs/reproduction.md).
Các công cụ phục hồi yêu cầu đúng record, source và đầu vào của lượt đó.
Khi chuyển một công cụ, kiểm các notebook, import và manifest đang tham chiếu.

`package_source.py --help` chỉ đọc hướng dẫn. Chạy lệnh đóng gói tạo
một ZIP mới trong `artifacts/releases/`. Kiểm source trước upload và tải
lại ZIP trên Drive để xác minh SHA-256.
## Xuất trang so sánh

`package_comparison.py --output-dir <thư_mục_mới>` xuất các ví dụ validation
đã khóa và bảng chỉ số đầy đủ, không chạy mô hình. Nguồn và checksum chọn
trong `configs/demo/comparison.yaml`. Bản `standalone.html` dùng cho hosting
tĩnh; thư mục nhiều tệp dùng với `run_demo.py --comparison-dir ...`.
Xem [hướng dẫn triển khai](../docs/deployment.md) cho Static Space và Docker.

`package_final_results.py` tính lại kết quả tập kiểm tra, đánh giá người chấm
và thẩm định cặp ưu tiên từ các tệp đã khóa, ghi `web/src/lib/final-results.json`
kèm SHA-256 từng nguồn cho trang Kết quả. `--check` chỉ kiểm tệp còn khớp nguồn.
