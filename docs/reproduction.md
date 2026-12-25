# Reproduction guide

## Source hiện hành và source của thí nghiệm

Mã nguồn hiện hành gồm các sửa cấu trúc và đóng gói sau khi benchmark
đã hoàn tất. Source mới vẫn dùng adapter và đầu ra đã lưu, nhưng có
checksum khác source của run cũ. Khi tiếp tục một run, dùng source và
launch record đã ghim của chính run đó. Không sửa manifest để bỏ kiểm
nguồn hoặc chạy lại train chỉ vì cách chia module thay đổi.

Manifest của lượt xuất prediction mới ghi cả tiện ích nhận diện artifact.
Nếu tiện ích đó đổi sau khi bắt đầu xuất, resume bị từ chối trước khi nạp
model. Run cũ và bảng kết quả bên dưới giữ source lịch sử để tái lập.

## Tái lập kết quả đã khóa

Mỗi lượt chạy dùng source đã ghim trong hồ sơ tương ứng.

| Phạm vi | Source release | SHA-256 |
|---|---|---|
| Benchmark test M0–M3 | `source_20261030_091738_603939` | `0d742f8c4ac771063f45bf11ce5bbc3de82316ceb5cca90c506548d57d4978c1` |
| Kiểm guard và demo ngày 31/10 | `source_20261031_130609_290375` | `aeb4954dc7e8dbed74bf3333db8daec6d09ca221c31290c1df95e2de5f2bb057` |
| Nghiệm thu web ngày 14/11 | `source_20261112_035727_962769` | `7b88ab9d67cd21697f351ddd95855f7fee20e0de079b3b4e8ed41915030a3b1f` |
| Nghiệm thu web FP32 ngày 18/11 | `source_20261118_034210_575614` | `d89be55fa5e0cb4f8546ae5106f69ab47d5201d473dcd80edacbee2f5e52f3b3` |

Từ thư mục repo, dùng PowerShell để tính lại bảng từ các prediction và
BERTScore đã lưu. Lệnh tạo một thư mục kết quả mới trong `TEMP`.

```powershell
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
$run = Join-Path $repo 'artifacts/final_test_20261031'
$release = 'source_20261030_091738_603939'
$sourceHash = '0d742f8c4ac771063f45bf11ce5bbc3de82316ceb5cca90c506548d57d4978c1'
$planHash = 'd06add22702bd350e7001c10dbcdbd299e93f52090df16a5d4fa2b445a18f8cb'
$work = Join-Path $env:TEMP ('vqa-test-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
$archive = Join-Path $repo "artifacts/releases/$release/$release.zip"
$source = & $python -B -X utf8 scripts/bootstrap_cloud_source.py --archive $archive --sha256 $sourceHash --work-root $work
if ($LASTEXITCODE -ne 0) { throw 'Source release verification failed' }
$program = Join-Path $source 'scripts/report_test.py'
$pythonArgs = @(
    $program, '--plan', (Join-Path $run 'plan.json'), '--plan-sha256', $planHash,
    '--annotations', (Join-Path $repo 'data/processed/vivqax/image_disjoint_v1/test.jsonl'),
    '--runs-root', $run,
    '--run', ('m3_seed42=' + (Join-Path $run 'm3_seed42_resume_20261030')),
    '--run', ('m3_seed43=' + (Join-Path $run 'm3_seed43_resume_20261031')),
    '--output-dir', (Join-Path $work 'result')
)
$roles = 'm0','m1','m2_seed42','m2_seed43','m2_seed44','m3_seed42','m3_seed43','m3_seed44'
foreach ($role in $roles) {
    $pythonArgs += '--semantic', ($role + '=' + (Join-Path $run "semantic_20261031/$role.json"))
}
$entry = 'import runpy, sys; from pathlib import Path; p=Path(sys.argv[1]); sys.path.insert(0, str(p.parents[1]/"src")); del sys.argv[0]; runpy.run_path(str(p), run_name="__main__")'
& $python -B -X utf8 -c $entry @pythonArgs
if ($LASTEXITCODE -ne 0) { throw 'Test reproduction failed' }
Write-Output (Join-Path $work 'result')
```

Lệnh chạy trên CPU. Giữ checksum của plan và ZIP source để việc tái lập
dùng đúng phiên bản suy luận. Bảng gốc có 15.744 prediction, mỗi lượt
1.968 câu. So sánh `metrics.csv` với
`artifacts/final_test_20261031/metrics_semantic_20261031/metrics.csv`.

Các bước smoke bên dưới là lịch sử khởi động dự án, không phải phần cần
chạy lại để tính bảng cuối.

## Chuẩn bị annotation và manifest

```bash
python scripts/prepare_vivqax.py
python scripts/download_coco_smoke.py
```

Tập smoke được cố định bằng seed `20260918`, gồm 400 ảnh train, 50 validation
và 50 test. Các ảnh trùng giữa validation và test không được chọn. Kết quả chuẩn:

- 500 ảnh JPEG hợp lệ;
- 588 cặp hỏi–đáp;
- 830 lời giải thích;
- không có ảnh trùng giữa ba split;
- SHA-256 của `coco_smoke_500.zip`:
  `4e0fce747dee9a1beaf36e2617deae6582115020d7c219f315525e329a4024f9`.

## Thứ tự thực nghiệm ban đầu (mốc lịch sử)

Kết quả hiện có ở [mô tả dự án](project_description.md), các bước còn lại ở
[kế hoạch thực hiện](research_plan.md). Danh sách dưới ghi thứ tự khởi động dự án.

1. Tạo môi trường và cài package.
2. Chạy notebook Colab bootstrap và kiểm tra đủ 500 ảnh.
3. Chạy inference M0 trên tập smoke.
4. Chạy SFT vài step trên tập smoke và xác nhận loss/checkpoint.
5. Chỉ sau khi smoke test đạt mới lấy đủ 28.180 ảnh.
6. Huấn luyện M1, tạo preference data, huấn luyện M2/M3.
7. Đóng băng checkpoint rồi đánh giá test.

## Cổng kiểm tra M0

Chạy trước 20 mẫu validation bằng `scripts/run_m0.py`. Mỗi bản ghi đầu ra phải
giữ model revision, seed, ID mẫu, đáp án chuẩn, lời giải thích chuẩn, đầu ra thô,
kết quả đã tách và thời gian suy luận. Không dùng test split ở giai đoạn chọn
prompt. Nếu 4-bit không khả dụng, bỏ `--load-in-4bit` và dùng runtime có đủ VRAM.
