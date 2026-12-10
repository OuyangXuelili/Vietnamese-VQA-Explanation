# Nghiên cứu cải thiện chất lượng lời giải thích trong hỏi đáp hình ảnh tiếng Việt

> Bản thảo nội dung để tra cứu. Bản báo cáo chính: [PDF](report.pdf) và [Google Docs](https://docs.google.com/document/d/1Gt2MX9FmRNixUExeFrE3OtSnqUrIeWenyT60MoFV4CU/edit).

Bản thảo báo cáo nghiên cứu, cập nhật ngày 13 tháng 11 năm 2026

## Tóm tắt

Đồ án nghiên cứu khả năng cải thiện lời giải thích trong hỏi đáp hình ảnh tiếng Việt bằng dữ liệu ưu tiên. Từ cùng Qwen2.5-VL-3B-Instruct, M1 được tinh chỉnh có giám sát trên 29.459 câu train. Hai nhánh tiếp theo cùng khởi đầu từ M1: M2 học thêm giải thích chosen bằng SFT, M3 học chosen và rejected bằng DPO với reference M1 cố định. Bộ thực nghiệm chính gồm 1.000 cặp trên 1.000 ảnh train; M2 và M3 đều học ba epoch với ba seed 42, 43, 44.

Trên 1.968 câu test thuộc 1.921 ảnh, M3 tăng 2,60 điểm BERTScore và 5,06 điểm ROUGE-L so với M2, nhưng EM giảm 2,61 điểm. M1 vẫn có điểm tương đồng giải thích cao nhất. Kết quả cho thấy lợi ích về tương đồng văn bản đi kèm suy giảm đáp án trong thiết lập đã đo; chưa có bằng chứng để kết luận DPO cải thiện mức hỗ trợ từ ảnh.

Hệ thống demo đã được kiểm bằng suy luận M1 thật trên T4, gồm ảnh ngoài dữ liệu, xử lý đầu vào sai, nạp lại và chặn lỗi số học. Đánh giá bởi người trên mẫu test cố định chưa hoàn tất. Báo cáo vì vậy tách kết quả tự động, kiểm kỹ thuật và phần chất lượng theo ảnh còn thiếu.

Từ khóa: VQA tiếng Việt, lời giải thích ngôn ngữ tự nhiên, Qwen2.5-VL, SFT, LoRA, DPO.

<!-- pagebreak -->

## 1. Bài toán và mục tiêu

### 1.1 Đầu vào và đầu ra

Đầu vào gồm ảnh I và câu hỏi q bằng tiếng Việt. Đầu ra gồm đáp án a và lời giải thích e. Với câu hỏi “Đây là loại thiết bị điện tử gì?”, mô hình có thể trả lời “máy tính” và giải thích “nó có một màn hình và bàn phím”. Lời giải thích cần hỗ trợ đáp án bằng chi tiết quan sát được, không chỉ nhắc lại câu hỏi hoặc thêm một mô tả nghe hợp lý.

Hệ thống không thực hiện nhận diện ảnh theo nghĩa chỉ gán nhãn toàn ảnh. Câu hỏi quyết định thông tin cần tìm: cùng một ảnh có thể được hỏi về vật thể, màu sắc, số lượng hoặc hoạt động. Phạm vi chính là ảnh đời thường trong ViVQA-X, câu hỏi tiếng Việt và giải thích ngắn. Nhận diện y khoa, suy luận pháp lý, đọc tài liệu dài và video không thuộc phạm vi đồ án.

### 1.2 Câu hỏi nghiên cứu

Từ cùng mô hình đã tinh chỉnh M1 và cùng tập giải thích tốt, việc học thêm cả giải thích tốt và giải thích kém bằng DPO có cải thiện mức độ lời giải thích được ảnh hỗ trợ so với chỉ SFT trên giải thích tốt hay không? Đồng thời, cần kiểm tra khả năng trả lời có bị giảm khi tối ưu phần giải thích.

Đối chứng M2 quan trọng vì cải thiện sau M3 có thể đến từ dữ liệu được sửa tốt hơn, không nhất thiết từ DPO. Nếu chỉ so M3 với M1, nghiên cứu không tách được tác động của phương pháp và tác động của dữ liệu bổ sung. M0 và M1 cho biết mức đóng góp của giai đoạn tinh chỉnh đầu; so M2 với M3 mới trả lời trực tiếp câu hỏi nghiên cứu chính.

### 1.3 Mục tiêu và đóng góp

Đồ án xây dựng pipeline dữ liệu có kiểm tra ảnh, split và nguồn gốc mẫu; triển khai bốn cấu hình trên cùng backbone; thiết kế đánh giá ghép cặp theo ảnh; và xây dựng giao diện hỏi đáp có lời giải thích. Đóng góp dự kiến nằm ở thực nghiệm có đối chứng và phân tích lỗi trong bối cảnh tiếng Việt, không phải đề xuất một kiến trúc nền mới.

Huấn luyện được và lưu được adapter chỉ chứng minh pipeline hoạt động. Một mô hình chỉ được xem là hữu ích sau khi có kết quả trên dữ liệu giữ lại và quan sát lỗi theo ảnh. Tiêu chí hoàn thành vì vậy bao gồm kết quả, hạn chế và minh chứng tái lập, không chỉ có notebook chạy thành công.

<!-- pagebreak -->

## 2. Cơ sở phương pháp

### 2.1 VQA và lời giải thích

Mô hình thị giác–ngôn ngữ kết hợp thông tin ảnh với câu hỏi để sinh văn bản. Qwen2.5-VL cung cấp một mô hình nền có khả năng xử lý ảnh và hội thoại; đồ án dùng phiên bản 3B để phù hợp GPU T4 [1]. Khả năng sẵn có không thay thế việc đánh giá trên dữ liệu tiếng Việt của dự án.

Lời giải thích ngôn ngữ tự nhiên giúp người dùng kiểm tra đầu ra, nhưng không tự chứng minh quá trình suy luận bên trong mô hình. Một câu giải thích đúng theo ảnh vẫn có thể là lý do được sinh sau đáp án. Đồ án đánh giá mức hỗ trợ theo ảnh và chi tiết không được ảnh chứng minh; không tuyên bố đo được tính trung thực nhân quả của cơ chế nội bộ. Việc kết hợp chấm tự động và chấm trực tiếp ảnh phù hợp với cách đặt vấn đề của benchmark e-ViL [2].

### 2.2 Tinh chỉnh có giám sát

SFT, viết tắt của supervised fine-tuning, huấn luyện mô hình sinh đầu ra tham chiếu từ ảnh và câu hỏi. Trong M1, chuỗi đích chứa đáp án và lời giải thích. Loss chỉ tính trên token phần trả lời; phần prompt và token ảnh được mask. Cách này tránh việc mô hình học tối ưu loss cho câu hỏi vốn đã có trong đầu vào.

M1 dùng toàn bộ 29.459 câu train, không phải chỉ một tập smoke. Số 3.683 là số lần cập nhật optimizer sau tích lũy gradient, không phải số ảnh, số câu đã học hoặc số checkpoint khác nhau. Một epoch nghĩa là các mẫu train được đi qua một lần theo lịch huấn luyện; không bảo đảm mô hình đã đạt mức tốt nhất có thể.

### 2.3 LoRA và lượng tử hóa

LoRA biểu diễn phần cập nhật trọng số bằng hai ma trận hạng thấp, thay vì tối ưu toàn bộ trọng số mô hình [3]. Trong đồ án, rank là 16, alpha là 32 và các module đích thuộc attention ngôn ngữ. Các trọng số nền được giữ cố định. Vì vậy, file adapter nhỏ hơn nhiều so với toàn bộ mô hình, thuận tiện lưu checkpoint và nối tiếp phiên cloud.

Đồ án áp dụng lượng tử hóa nền 4-bit NF4, double quantization và huấn luyện adapter theo hướng QLoRA [4]. Compute dùng FP16 trên T4; không suy từ cấu hình bfloat16 mặc định của model sang dtype thực tế của run. Gradient checkpointing giảm bộ nhớ kích hoạt, đổi lại thêm tính toán. Máy local xử lý dữ liệu, kiểm thử và tài liệu; không huấn luyện Qwen trên CPU.

<!-- pagebreak -->

### 2.4 Tối ưu ưu tiên trực tiếp

Mỗi mẫu preference gồm cùng ảnh, câu hỏi và đáp án, nhưng có hai giải thích: chosen là phía tốt hơn, rejected là phía có vấn đề. DPO tối ưu mức ưu tiên tương đối của policy so với một reference cố định [5]. Trong đồ án, reference là M1 đã chọn, không phải mô hình nền khi tắt adapter.

Ký hiệu x = (I, q), y+ = (a, e+) và y− = (a, e−). Đặt rθ(x, y) = log πθ(y | x) − log πref(y | x). Loss được viết:

L_DPO = −E[log σ(β × (rθ(x, y+) − rθ(x, y−)))].

β được cố định ở 0,1. Log-probability chỉ tính trên completion; policy và reference đều nhận cùng ảnh. Cả đáp án và giải thích nằm trong completion, dù đáp án của hai phía được giữ giống nhau. Vì vậy đây không phải loss chỉ dành cho các từ giải thích theo nghĩa tuyệt đối. Reference không cập nhật trong run M3 và trạng thái này đã được kiểm sau train.

### 2.5 Liên hệ với nghiên cứu trước

ViVQA-X cung cấp bộ hỏi đáp tiếng Việt có giải thích dựa trên VQA-X và ảnh COCO 2014 [6]. Đồ án sử dụng bộ này làm nguồn, không nhận là tự xây dựng toàn bộ dữ liệu. Các hướng preference đa phương thức như POVID và mDPO cho thấy cần quan tâm đến điều kiện ảnh khi học ưu tiên [7, 8]. Thiết lập hiện tại áp dụng DPO với cả policy và reference cùng nhìn ảnh, nhưng không tái lập toàn bộ POVID hoặc mDPO.

| Công trình | Vai trò trong đồ án | Khác biệt cần nêu |
|---|---|---|
| Qwen2.5-VL | Backbone thị giác–ngôn ngữ | Chỉ dùng bản 3B, không khảo sát nhiều kiến trúc |
| ViVQA-X | Dữ liệu hỏi đáp và giải thích | Dùng split tách ảnh của dự án |
| e-ViL | Tham khảo đánh giá lời giải thích | Không công bố điểm trên benchmark e-ViL |
| LoRA / QLoRA | Giảm chi phí tinh chỉnh | Thông số riêng, đo thực tế trên T4 |
| DPO | Mục tiêu học từ cặp ưu tiên | Tập nhỏ, có negative tổng hợp |
| POVID / mDPO | Tham khảo preference đa phương thức | Không gọi triển khai hiện tại là tái lập hai phương pháp |

<!-- pagebreak -->

## 3. Dữ liệu

### 3.1 Nguồn dữ liệu và ảnh

ViVQA-X sử dụng ảnh COCO 2014. Repository tác giả mô tả 32.886 cặp hỏi đáp và 41.817 lời giải thích; pipeline có bước dịch từ nguồn tiếng Anh rồi chọn lọc, hậu xử lý [6]. Số lời giải thích không nhất thiết bằng số câu hỏi vì một câu có thể có nhiều tham chiếu. Không mô tả toàn bộ nhãn như dữ liệu tiếng Việt được người bản ngữ viết độc lập.

Đồ án chỉ lấy ảnh liên quan tới các ID dữ liệu cần dùng, không tải toàn bộ COCO để tăng quy mô danh nghĩa. Kho đã kiểm gồm 28.180 ảnh. File ảnh và annotation là hai thành phần khác nhau: ảnh không tự chứa câu hỏi, đáp án hoặc lời giải thích. Annotation chuẩn hóa giữ ID gốc và liên kết ảnh để đối chiếu được với nguồn.

### 3.2 Kiểm tra và tách ảnh

Pipeline kiểm file thiếu, ảnh hỏng, nhãn rỗng, liên kết ID, nội dung trùng và trùng ảnh giữa các split. Kiểm tra phát hiện 48 ảnh dùng chung giữa validation và test trong split nguồn. Đồ án bỏ 52 câu validation gắn với các ảnh đó, giữ nguyên train và test, rồi cố định split mới với tên image_disjoint_v1.

| Split | Số câu ở nguồn chuẩn hóa | Số câu dùng thực nghiệm |
|---|---:|---:|
| Train | 29.459 | 29.459 |
| Validation | 1.459 | 1.407 |
| Test | 1.968 | 1.968 |
| Tổng | 32.886 | 32.834 |

Tách theo ảnh chặt hơn chỉ tách ID câu hỏi: hai câu khác nhau vẫn có thể dùng cùng một ảnh. Sửa split được thực hiện trước đánh giá cuối và không dựa vào việc mô hình trả lời đúng hay sai. Kết quả của dự án không được so trực tiếp như cùng protocol với bảng dùng split gốc của bài báo.

### 3.3 Phạm vi chống rò rỉ

Không dùng test để chọn checkpoint, prompt, cặp preference hoặc learning rate. Kiểm tách ảnh chỉ bảo đảm các split của đồ án không dùng chung ảnh; chưa loại trừ ảnh COCO từng xuất hiện trong tiền huấn luyện Qwen. Hạn chế này cần giữ trong báo cáo thay vì tuyên bố không có mọi dạng rò rỉ dữ liệu.

Ảnh và nhãn không được đưa vào Git hoặc source ZIP. Trước khi phát hành dữ liệu ra ngoài, cần kiểm riêng điều kiện sử dụng và phân phối lại của nguồn. Việc tải được repository không đồng nghĩa với quyền công bố lại tất cả ảnh và nhãn.

<!-- pagebreak -->

### 3.4 Bộ cặp ưu tiên

Bộ chính được khóa ngày 15/10, gồm 1.000 cặp trên 1.000 ảnh train khác nhau. Sau kiểm chéo 100 cặp và rà có mục tiêu 37 cặp, 20 cặp bị rút khỏi pool 1.137 cặp ban đầu. Từ 1.117 cặp còn lại, chọn ngẫu nhiên không hoàn lại 1.000 cặp, giữ 117 cặp dự phòng. Việc chọn bộ train diễn ra trước phép sàng lọc chỉ đọc chữ và trước đánh giá test.

Hai phía của một cặp dùng cùng ảnh, câu hỏi và đáp án. Chosen phải hỗ trợ đáp án bằng chi tiết phù hợp; rejected chứa một vấn đề cụ thể về thuộc tính, vật thể hoặc quan hệ và hành động. Hai câu đều đúng nhưng khác văn phong không tạo thành đối lập đủ rõ. Bộ 186 cặp trước đó chỉ phục vụ kiểm triển khai, không góp vào bảng kết quả chính.

| Thành phần bộ chính | Số lượng |
|---|---:|
| Cặp và ảnh train khác nhau | 1.000 |
| Chosen được xây dựng trong quy trình tạo cặp | 1.000 |
| Rejected tổng hợp có kiểm soát | 992 |
| Rejected giữ nguyên output M1 | 8 |
| Cặp có xác minh độc lập bởi người | 0 |

Các nhãn được xây dựng và rà bằng quy trình hỗ trợ mô hình; đây là dữ liệu tổng hợp có kiểm tra, không phải 1.000 lỗi M1 tự nhiên hay bộ nhãn người độc lập. Hồ sơ nguồn và các lần rút cặp được giữ nguyên. Việc kiểm metadata đạt không chứng minh từng nhãn đều đúng với ảnh.

### 3.5 Rủi ro của bộ cặp

Phép sàng lọc dùng đặc trưng unigram và bigram, hồi quy logistic, chia năm fold theo ảnh. Trên đúng bộ đã khóa, bộ xếp hạng chỉ đọc chữ đạt 62,55%, cao hơn mức ngẫu nhiên 50%. Đây là cảnh báo về tín hiệu ngôn ngữ trong cặp, không phải kết quả Qwen và không chứng minh Qwen bỏ qua ảnh. Tỷ lệ 61,7% của snapshot trước rà lại không được dùng thay số liệu của bộ chính.

Negative tổng hợp chiếm 99,2%, còn toàn bộ chosen được xây dựng trong quy trình tạo cặp. Phân bố này có thể khiến mô hình học cách diễn đạt hoặc loại bỏ lỗi theo recipe. Do chưa có ablation tách ảnh hưởng của nguồn chosen và rejected, kết quả hiện tại không xác định riêng được nguyên nhân của thay đổi chất lượng. Đối chứng đổi ảnh và chấm theo ảnh được dùng để kiểm bổ sung, không lấy điểm văn bản làm bằng chứng thay thế.

Validator kiểm ID, split train, trùng ảnh, đáp án hai phía và nguồn bản ghi. Các tệp khóa được nhận diện bằng hash để phát hiện đổi dữ liệu ngoài ý muốn. Hash chứng minh sự toàn vẹn, không phải chất lượng giải thích.

<!-- pagebreak -->

## 4. Triển khai

### 4.1 Tổ chức mã nguồn

Logic xử lý dữ liệu, huấn luyện, suy luận và đánh giá nằm trong src/vqa_explanation. scripts cung cấp các lệnh chạy, configs giữ tham số thí nghiệm và đường dẫn theo môi trường. Notebook chỉ kết nối cloud, gọi pipeline và hiển thị output. Cách tách này cho phép kiểm logic bằng test ở local mà không phải mở Colab cho từng thay đổi nhỏ.

| Thành phần | Trách nhiệm |
|---|---|
| src/vqa_explanation/data | Đọc, chuẩn hóa và audit dữ liệu |
| src/vqa_explanation/training | SFT, DPO, collator và kiểm resume |
| src/vqa_explanation/inference | Sinh và xuất prediction theo ID |
| src/vqa_explanation/evaluation | Metric, so sánh và chấm mù |
| configs / scripts | Khai báo thí nghiệm và điều phối CLI |
| notebooks / app | Điều phối Colab và giao diện demo |

### 4.2 Local và cloud

Local giữ source, dữ liệu đã chuẩn hóa, kiểm thử, tài liệu và bản chứng cứ đã tải về. Colab giữ môi trường GPU của từng phiên; ảnh được chuẩn bị trong ổ làm việc runtime, còn checkpoint và log cần thiết được ghi vào kho Drive dự án. Không xem thư mục /content như nơi lưu bền vững: nó có thể mất khi runtime kết thúc.

Đường dẫn local và cloud được chọn qua cấu hình môi trường. Code dùng lại trong src không gắn cứng với MyDrive hoặc một tài khoản Google. Git quản lý source/config/test/tài liệu, không quản lý model weights hoặc toàn bộ ảnh. Drive giữ gói source đã ghim, dữ liệu và run; các source release cũ không được ghi đè khi cập nhật báo cáo.

### 4.3 Kiểm thử và minh chứng

Kiểm thử bao gồm schema, split, completion masking, reference DPO, resume, nguồn prediction và API demo. Bản mã có guard ngày 31/10 đã qua Ruff và 1.558 test local, gồm kiểm lịch sử. Các phép kiểm này đánh giá hành vi phần mềm; chất lượng mô hình được đo riêng bằng prediction và đánh giá theo ảnh.

Minh chứng huấn luyện gồm notebook có output, trainer state, run report và adapter. Notebook đã thực thi được lưu như lịch sử; source template tách khỏi bản có output. Thử nghiệm chạy tiếp từ checkpoint cùng trạng thái, không đổi tên một lượt kiểm ngắn thành kết quả huấn luyện chính.

<!-- pagebreak -->

### 4.4 Cấu hình bốn nhánh

| Nhánh | Khởi tạo | Dữ liệu học | Mục tiêu |
|---|---|---|---|
| M0 | Qwen2.5-VL-3B-Instruct | Không tinh chỉnh ở đồ án | Baseline có sẵn |
| M1 | M0 và LoRA | 29.459 câu train | SFT đáp án và giải thích |
| M2 | M1 checkpoint-3683 | Chosen của 1.000 cặp | SFT bổ sung |
| M3 | M1 checkpoint-3683 | Cùng 1.000 cặp chosen và rejected | DPO với reference M1 cố định |

M0–M3 là bốn cấu hình của một backbone. Thiết kế tập trung so phương pháp học trong cùng mô hình; chưa khảo sát mức khái quát sang kiến trúc khác.

| Tham số | M1 | M2 và M3 chính |
|---|---|---|
| Seed huấn luyện | 42 | 42, 43, 44 |
| Epoch và update | 1 epoch, 3.683 update | 3 epoch, 375 update mỗi nhánh mỗi seed |
| Learning rate | 2 × 10⁻⁵ | 1 × 10⁻⁵ |
| Batch và tích lũy gradient | 1 và 8 | 1 và 8 |
| LoRA rank và alpha | 16 và 32 | 16 và 32 |
| Dropout | 0,05 | Tắt ở cả hai nhánh |
| Min và max pixels | 200.704 và 200.704 | 200.704 và 200.704 |
| Nền và compute trên T4 | 4-bit NF4 và FP16 | 4-bit NF4 và FP16 |
| Chọn checkpoint | Loss trên 256 câu validation cố định | Cuối epoch thứ ba |

M2 và M3 dùng cùng chosen, seed, learning rate, số epoch và effective batch. M3 có thêm rejected và reference, nên thiết kế không cân bằng tổng lượng tính toán giữa hai phương pháp. M3 dùng beta 0,1. Mỗi seed nạp lại cùng M1; các seed không học nối tiếp nhau. Trong thiết lập tắt dropout, thay seed chủ yếu thay thứ tự xáo trộn dữ liệu. SD qua ba seed phản ánh mức biến động trong phạm vi này.

Đối chứng learning rate 5 × 10⁻⁶ chạy riêng ở seed 42, giữ bộ 1.000 cặp và ba epoch. Đối chứng chỉ có validation, không nhập vào trung bình ba seed hoặc bảng test chính.

### 4.5 Lịch sử nối tiếp M1

M1 từng bị ngắt runtime; các lần nối tiếp dùng checkpoint và trạng thái optimizer đã lưu. Checkpoint-600, -800 hoặc -1.200 là mốc tiến trình, không phải các mô hình mới theo phương pháp khác. M1 cuối hoàn tất 3.683 update. Chọn checkpoint dựa vào loss trên 256 câu validation cố định; prediction được đánh giá trên đủ 1.407 câu. Báo cáo cần phân biệt hai quy mô này thay vì nói loss đã đo trên toàn validation.

<!-- pagebreak -->

## 5. Thiết kế đánh giá

### 5.1 Validation và test

Validation gồm 1.407 câu trên 1.383 ảnh, dùng để chọn M1 và thực hiện các đối chứng đã khai báo. Đánh giá test gồm 1.968 câu trên 1.921 ảnh, được xuất sau khi khóa thiết kế. M0 và M1 là hai baseline cố định; M2 và M3 có ba seed, tạo tổng cộng tám identity và 15.744 prediction test. Mỗi câu có cùng ảnh và tham chiếu giữa các identity.

Nguồn inference, adapter, prompt, độ phân giải, dtype và cách sinh được ghim trong plan. Chỉ lập bảng khi đủ ID và manifest hợp lệ. Câu sai định dạng hoặc rỗng vẫn ở trong mẫu số. Bộ xuất nối tiếp từ prefix JSONL khi Colab ngắt; không thay output cũ bằng lần chạy theo cấu hình khác.

Hướng dẫn đánh giá theo ảnh được khóa từ validation trước sinh test theo amendment ngày 30/10. Tuy nhiên, luyện chấm và chấm bởi người chưa hoàn tất. Thứ tự thực hiện này được ghi riêng để tránh nhầm đã có nhãn người trước khi xuất test.

### 5.2 Chỉ số tự động

Exact Match kiểm đáp án trùng sau chuẩn hóa theo implementation đã khóa. Token F1 bổ sung mức khớp token. Hai điểm này có thể đánh giá thấp đáp án đồng nghĩa và phụ thuộc cách chuẩn hóa; không tương đương hoàn toàn với điểm VQA consensus trên bộ có nhiều đáp án người.

ROUGE-L đo mức trùng chuỗi con chung giữa lời giải thích sinh và tham chiếu. BERTScore F1 dùng biểu diễn ngữ cảnh để đo gần nghĩa; run đã có dùng multilingual BERT cased, layer 9, không IDF và không rescale. Cả hai không trực tiếp chứng minh chi tiết được ảnh hỗ trợ. Một câu bịa vật thể có thể gần văn bản tham chiếu và vẫn đạt điểm cao.

Chỉ số thang 0–1 được nhân 100 khi lập bảng. Chênh lệch 0,2992 trở thành 29,92 điểm trên thang 100, không gọi là tăng tương đối 29,92%. Báo cáo giữ số liệu gốc và làm tròn hai chữ số cho bảng trình bày.

### 5.3 Khoảng tin cậy và chấm theo ảnh

So sánh dùng paired image-cluster bootstrap: lấy mẫu lại theo ảnh, giữ các câu thuộc cùng ảnh và giữ ghép cặp giữa mô hình. Có 2.000 lần lấy mẫu, seed bootstrap 42, khoảng percentile 95%. Các điểm được tính theo câu hỏi, còn đơn vị lấy mẫu lại là ảnh.

CI được trình bày riêng cho từng seed và chỉ số; đây không phải kiểm định đồng thời đã hiệu chỉnh nhiều phép so sánh. Mean và độ lệch chuẩn mẫu qua ba seed đo một nguồn biến động khác. Không coi CI theo ảnh là độ ổn định qua nhiều lần huấn luyện, cũng không coi mean ± SD là CI 95%.

Gói chấm cuối cố định 200 ảnh test, một câu mỗi ảnh, cùng ID cho M0, M1, M2 và M3 ở seed đại diện 42. Output được ẩn tên và xáo thứ tự. Các tiêu chí gồm đáp án, mức hỗ trợ của giải thích 0–2 và chi tiết không được ảnh chứng minh. Chênh lệch hỗ trợ M3–M2 là chỉ số chính đã dự kiến. Hiện chưa có nhãn người hoàn chỉnh để tính điểm này hoặc độ đồng thuận. Bản rà máy trên ảnh chỉ là tài liệu tham khảo, không được quy thành kết quả chấm người.

<!-- pagebreak -->

## 6. Kết quả thực nghiệm

### 6.1 Validation qua ba seed

| Cấu hình | EM | Token F1 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|
| M0 | 41,01 | 52,41 | 27,05 | 75,82 |
| M1 | 70,93 | 75,11 | 44,29 | 82,47 |
| M2 | 69,56 ± 0,29 | 74,17 ± 0,29 | 30,26 ± 0,06 | 76,55 ± 0,01 |
| M3 | 69,27 ± 0,47 | 73,75 ± 0,33 | 35,16 ± 1,45 | 79,26 ± 0,54 |

Bảng 6.1. Điểm trên 1.407 câu validation. M2 và M3 là mean ± độ lệch chuẩn mẫu của ba seed; M0 và M1 mỗi cấu hình có một baseline cố định. Tất cả điểm nhân 100.

M1 tăng rõ điểm đáp án và tương đồng giải thích so với M0. Hai nhánh học bổ sung không vượt M1 về ROUGE-L hoặc BERTScore trong thiết lập chính. M3 có BERTScore cao hơn M2, trong khi đáp án giảm nhẹ trên validation. Vì hai loại chỉ số đo khác nhau, kết quả này chưa xác lập lợi ích về hỗ trợ theo ảnh.

### 6.2 Test cuối

| Cấu hình | EM | Token F1 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|
| M0 | 41,36 | 53,16 | 27,74 | 75,92 |
| M1 | 70,17 | 75,21 | 44,52 | 82,48 |
| M2 | 70,33 ± 0,44 | 75,36 ± 0,40 | 30,42 ± 0,10 | 76,58 ± 0,04 |
| M3 | 67,72 ± 0,36 | 73,11 ± 0,31 | 35,47 ± 1,31 | 79,17 ± 0,45 |

Bảng 6.2. Điểm trên đủ 1.968 câu test, kể cả output rỗng và sai định dạng. Mean ± SD áp dụng cho ba seed M2 và M3. Chênh lệch được tính từ điểm chưa làm tròn, nên có thể lệch 0,01 so với phép trừ hai ô đã làm tròn.

![Điểm test của bốn cấu hình](figures/test_scores.png)

Hình 6.1. Cột biểu diễn điểm trung bình; vạch sai số của M2 và M3 là một độ lệch chuẩn mẫu. Ba chấm đen là điểm từng seed. M0 và M1 không có vạch SD vì không được huấn luyện lại qua ba seed.

So với M2, M3 tăng 5,06 điểm ROUGE-L và 2,60 điểm BERTScore; EM giảm 2,61 và Token F1 giảm 2,25 điểm. Trong tập test này, mức giảm EM lớn hơn chênh lệch trên validation. Kết quả chính vì vậy là sự đánh đổi giữa đáp án và tương đồng giải thích, không phải cải thiện đồng thời hai đầu ra. M1 vẫn có ROUGE-L và BERTScore cao hơn cả M2 lẫn M3.

### 6.3 Chênh lệch ghép cặp trên test

| Seed | Chênh lệch EM và CI 95% | Chênh lệch BERTScore và CI 95% |
|---|---:|---:|
| 42 | -3,05 [-4,45; -1,58] | +3,04 [+2,82; +3,25] |
| 43 | -2,08 [-3,56; -0,61] | +2,66 [+2,44; +2,86] |
| 44 | -2,69 [-4,22; -1,16] | +2,08 [+1,88; +2,28] |

Bảng 6.3. M3 trừ M2 theo từng seed, đơn vị điểm trên thang 100. CI 95% lấy mẫu lại theo 1.921 ảnh, 2.000 lần. Các khoảng chỉ đo bất định tập ảnh trong các run đã có.

![Chênh lệch M3 so với M2 và khoảng tin cậy](figures/paired_test_deltas.png)

Hình 6.2. Điểm là chênh lệch từng seed; đoạn ngang là CI 95%. Mốc 0 biểu diễn không có chênh lệch. Bảng đầy đủ bốn chỉ số từng seed được giữ trong tệp CSV kèm báo cáo.

Kết quả BERTScore không được diễn giải thành cải thiện độ trung thực theo ảnh. BERTScore dùng văn bản tham chiếu, còn loss preference có thể tác động cách diễn đạt và độ dài. Do chưa có nhãn người trên test, giả thuyết giải thích được ảnh hỗ trợ tốt hơn vẫn chưa được kiểm chứng trực tiếp.

### 6.4 Đối chứng đổi ảnh

| Nhánh seed 42 | EM ảnh đúng | EM ảnh đổi | Mức giảm EM |
|---|---:|---:|---:|
| M1 | 68,00 | 16,50 | 51,50 |
| M2 | 69,50 | 17,50 | 52,00 |
| M3 | 69,00 | 17,50 | 51,50 |

Bảng 6.4. Đối chứng trên 200 câu validation ở seed 42. Khi đổi ảnh, đáp án vẫn được chấm với tham chiếu ban đầu; EM ảnh đổi không phải độ đúng đối với nội dung của ảnh thay thế.

Cả ba nhánh giảm EM khoảng 51,5 đến 52,0 điểm, cho thấy đáp án nhạy với điều kiện ảnh. Mức giảm của M3 không lớn hơn M2 trong mẫu này. Phép đo chưa cho thấy ưu thế của M3 về phụ thuộc ảnh, cũng không xác nhận rằng từng chi tiết trong lời giải thích đều đúng.

### 6.5 Đối chứng learning rate

| Nhánh seed 42 | Learning rate | EM validation | BERTScore validation |
|---|---:|---:|---:|
| M2 | 1 × 10⁻⁵ | 69,72 | 76,56 |
| M2 | 5 × 10⁻⁶ | 70,29 | 77,16 |
| M3 | 1 × 10⁻⁵ | 69,51 | 79,74 |
| M3 | 5 × 10⁻⁶ | 71,07 | 81,65 |

Bảng 6.5. Cùng seed 42, 1.000 cặp và ba epoch, chỉ so validation. Cấu hình LR thấp cho điểm cao hơn trong lượt đối chứng, nhưng chỉ có một seed và chưa xuất test. Không dùng bảng này để thay cấu hình chính hoặc chọn lại mô hình theo test. Kết quả gợi ý độ nhạy theo LR trong phạm vi đã khảo sát, chưa chỉ ra giá trị tối ưu tổng quát.

### 6.6 Thay đổi đáp án và độ dài giải thích

| Seed | Cả hai khớp | M3 khớp thêm | M3 mất khớp | Cả hai không khớp |
|---|---:|---:|---:|---:|
| 42 | 1259 | 75 | 135 | 499 |
| 43 | 1253 | 86 | 127 | 502 |
| 44 | 1237 | 88 | 141 | 502 |

Bảng 6.6. Trạng thái khớp EM giữa M2 và M3 trên cùng 1.968 câu test. M3 khớp thêm là M2 không khớp nhưng M3 khớp; mất khớp là chiều ngược lại. Mỗi hàng bao phủ toàn bộ câu test. Đây là khớp tham chiếu sau chuẩn hóa, không phải xác nhận độ đúng ngữ nghĩa của mọi đáp án.

Cả ba seed đều có số câu mất khớp lớn hơn số câu khớp thêm. Ở seed 42, M3 khớp thêm 75 câu nhưng mất khớp 135 câu, chênh 60 câu, tương ứng giảm 3,05 điểm EM. Phân tích này mô tả mức thay đổi đầu ra; không quy mọi trường hợp mất khớp thành lỗi thị giác khi chưa xem ảnh và đáp án tương đương.

| Nhánh | Độ dài giải thích trung bình |
|---|---:|
| M0 | 21,31 |
| M1 | 8,99 |
| M2 | 13,20 ± 0,10 |
| M3 | 16,49 ± 1,61 |

Bảng 6.7. Độ dài tính bằng số đơn vị tách bởi khoảng trắng, lấy trung bình trên đủ 1.968 output, gồm cả giải thích rỗng. Đây không phải số token của tokenizer Qwen hoặc số từ tiếng Việt đã tách từ. M2 và M3 trình bày mean ± SD của ba trung bình theo seed.

M3 sinh giải thích dài hơn M2 trong cả ba seed. Vì độ dài và cách diễn đạt cùng thay đổi, tăng ROUGE-L hoặc BERTScore chưa đủ để tách tác động của nội dung và hình thức. Chưa thực hiện đối chứng kiểm soát độ dài, nên không kết luận độ dài gây ra chênh lệch chỉ số. Các bảng này là phân tích mô tả sau khi có prediction, không dùng để chọn lại mô hình.

### 6.7 Output lỗi và giới hạn đánh giá

Phép rà Unicode trên 1.968 phản hồi mỗi lượt phát hiện chữ Hán hoặc kana ở 6 phản hồi M1, 20–21 phản hồi M2 và 64–67 phản hồi M3. Phép rà khoanh vùng đầu ra cần xem lại vì tên riêng hoặc chữ xuất hiện thật trên ảnh cũng có thể dùng những ký tự này.

M0 có 1.962 trên 1.968 output đúng định dạng; mỗi identity còn lại có 1.967. Câu 429761001 sinh 128 dấu chấm than ở cả tám lượt. Ảnh vẫn mở được và hash khớp. Phép chẩn đoán M0 phát hiện NaN ở đầu ra vision rồi lan đến logits. Prediction gốc và mẫu số test được giữ nguyên.

Sau benchmark, guard kiểm output không hữu hạn đã được bổ sung cho suy luận. Kiểm riêng trên T4 ở M0 và M1 tái hiện lỗi, chặn yêu cầu lỗi và xử lý được ảnh control tiếp theo. Guard không sửa nguyên nhân gốc và không thay bảng điểm test. Không dùng output chẩn đoán bốn token làm một prediction thay thế.

Những kết quả đã hoàn tất gồm metric tự động, CI từng seed, đối chứng validation và kiểm chức năng demo. Mục 6.8 trình bày điểm rà tham khảo theo ảnh. Đánh giá độc lập bởi người và độ đồng thuận vẫn chưa hoàn tất.

### 6.8 Rà lời giải thích theo ảnh

Bộ rà tham khảo gồm 800 đầu ra trên 200 ảnh test đã khóa. M2 và M3 dùng seed huấn luyện 42. Điểm được tạo trong lượt rà bằng mô hình thị giác; ngày 13/11 mở lại 30 ảnh, kiểm 120 đầu ra và điều chỉnh năm điểm hỗ trợ. Các đánh giá ngoài phạm vi mở lại được kế thừa. Chưa có nhãn chấm độc lập bởi người.

Mức hỗ trợ 0, 1 và 2 tương ứng với thiếu bằng chứng liên quan, có hỗ trợ một phần và có bằng chứng rõ. Các trường hợp chưa chắc vẫn nằm trong mẫu số 200. Việc điều chỉnh chỉ thay điểm và ghi chú, giữ nguyên câu hỏi, đáp án và lời giải thích.

So trên cùng ảnh, M3 có mức hỗ trợ cao hơn M2 ở 39 ảnh, thấp hơn ở 37 ảnh và bằng nhau ở 124 ảnh. Chênh lệch trung bình là +0,005 trên thang 0–2, CI 95% từ -0,085 đến +0,100. Khoảng dùng 2.000 lượt bootstrap theo ảnh với các nhãn tham khảo hiện có.

Ở câu 206176002, cả hai nhánh trả lời xe máy. M2 mô tả bốn bánh, còn M3 ghi đúng hai bánh. Ở câu 434700002, cả hai trả lời có Mercedes-Benz. M2 xác định logo trên bảng phía sau sân, còn M3 đặt logo trên quần của người chơi.

| Nhánh | Hỗ trợ 0 | Hỗ trợ 1 | Hỗ trợ 2 | Chi tiết sai rõ | Chi tiết chưa chắc |
| --- | --- | --- | --- | --- | --- |
| M0 | 42 | 88 | 70 | 55 | 60 |
| M1 | 33 | 74 | 93 | 23 | 63 |
| M2 | 22 | 105 | 73 | 60 | 59 |
| M3 | 19 | 110 | 71 | 53 | 65 |

Bảng 6.8. Điểm rà tham khảo theo ảnh, mỗi nhánh 200 đầu ra. Phạm vi và nguồn được lưu tại [hồ sơ rà ngày 13/11](../../artifacts/output_review/test_200_20261113/README.md).

### 6.9 Đối chứng giữ đáp án

M4 thêm 0,1 lần NLL trên token đáp án vào loss DPO. M3 và M4 dùng cùng checkpoint xuất phát, 1.000 cặp và 375 update ở seed 42. Bảng dùng cùng 1.407 câu validation trên 1.383 ảnh.

So với M3, M4 tăng 0,53 điểm BERTScore với CI 95% từ +0,37 đến +0,69. EM chênh −0,07 điểm với CI 95% từ −1,85 đến +1,63. Khoảng tin cậy của EM bao gồm 0. Phạm vi kết quả hiện tại là một seed trên validation.

Trong lượt rà mô tả 30 ảnh validation, M1 có 11 lời giải thích đạt mức hỗ trợ 2, M3 có 14 và M4 có 10. M4 có mức hỗ trợ cao hơn M3 ở một ảnh, thấp hơn ở năm ảnh và bằng nhau ở 24 ảnh.

Phân tích từng câu cho thấy M4 khớp thêm 72 nhưng mất khớp 73 đáp án so với M3. Trong nhóm có/không, 46 lượt đổi trạng thái EM chỉ đổi cách khẳng định “có” và “đúng”: 21 lượt thêm khớp, 25 lượt mất khớp. Vì vậy, các chuyển trạng thái EM không được xem trực tiếp là số câu sửa đúng hoặc làm sai theo ảnh. Cách tính benchmark được giữ nguyên.

| Nhánh | EM | Token F1 | ROUGE-L | BERTScore |
| --- | --- | --- | --- | --- |
| M1 | 70,93 | 75,11 | 44,29 | 82,47 |
| M3 | 69,51 | 73,92 | 36,45 | 79,74 |
| M4 | 69,44 | 74,40 | 37,90 | 80,27 |

Bảng 6.9. M1, M3 và M4 trên validation. Các chỉ số trình bày trên thang 100.

### 6.10 Đối chứng cùng câu hỏi trên hai ảnh

Bộ bổ sung gồm 30 cặp từ VQA v2 trên COCO val2014, chia đều ba nhóm màu sắc, số lượng và sự hiện diện. Mỗi cặp giữ cùng câu hỏi tiếng Việt nhưng có hai đáp án khác nhau. 60 ảnh được đối chiếu ID và SHA-256 với ViVQA-X trước suy luận.

M1, M2, M3 và M4 dùng cùng prompt, cấu hình suy luận 4-bit FP16 và giới hạn 128 token. M2–M4 dùng seed huấn luyện 42. Toàn bộ 240 đầu ra đã hoàn tất, đúng định dạng và không có lỗi số học trong lượt này.

| Nhánh | Đúng từng ảnh /60 | Đúng cả cặp /30 | Đổi đáp án /30 | Lẫn hệ chữ khác /60 |
| --- | --- | --- | --- | --- |
| M1 | 57 | 28 | 30 | 0 |
| M2 | 58 | 28 | 30 | 2 |
| M3 | 56 | 26 | 28 | 1 |
| M4 | 58 | 28 | 30 | 1 |

Bảng 6.10. Kết quả trên 30 cặp ảnh. Cột đổi đáp án đếm hai ảnh có câu trả lời khác nhau, kể cả khi câu trả lời sai. Cột cuối đếm đầu ra có chữ ngoài hệ Latin.

M4 đúng cả cặp ở 28/30 cặp, M3 đạt 26/30. Hai cặp M4 sửa được thuộc nhóm sự hiện diện, với câu hỏi về bờm hồng và đồng hồ. M1 và M2 cũng đạt 28/30 cặp. Tại câu hỏi có/không P04-B, cả bốn nhánh trả lời “nằm”.

Các ảnh trong mỗi cặp có thể khác ở nhiều chi tiết. Kết quả mô tả bộ 30 cặp đã chọn và một seed của các nhánh bổ sung. Nguồn dữ liệu, cấu hình và đầu ra gốc nằm trong [hồ sơ đối chứng](../../artifacts/contrast_pairs_20261112/README.md).

<!-- pagebreak -->

## 7. Demo và khả năng tái lập

### 7.1 Hệ thống hỏi đáp

Giao diện nhận ảnh và câu hỏi tiếng Việt, trả đáp án cùng giải thích. Backend dùng FastAPI; frontend dùng HTML, CSS và JavaScript. Chế độ replay chỉ đọc kết quả đã lưu của 12 ảnh validation, chọn theo ID; chế độ live suy luận ảnh mới bằng M1 checkpoint-3683 đã khóa trước test. Việc dùng M1 cho demo không phải quyết định chọn mô hình sau khi xem bảng test.

Ngày 27/10, giao diện đã chạy M1 thật trên T4 với ba ảnh mẫu ngoài dữ liệu, thời gian 2,69 đến 6,21 giây. Các thao tác copy, zoom, lịch sử, reload, Ctrl+Enter và bố cục 390 px đã được kiểm. Ba ví dụ không đủ để ước lượng chất lượng ngoài miền.

### 7.2 Nghiệm thu ổn định trên GPU

Ngày 31/10, bộ kiểm live chạy lại ba ca validation ngoài danh sách replay và một ca sau nạp lại. Cả bốn có đáp án và giải thích đúng định dạng, output nạp lại trùng nguyên văn. Ba output validation cũng trùng bản trước bổ sung guard. Thời gian suy luận lần lượt 3,868, 2,233, 2,627 giây; sau nạp lại 3,000 giây. Toàn lượt kiểm 78,6 giây, VRAM cấp phát cực đại 5,36 GiB.

Kiểm API nội bộ xác nhận đầu vào sai trả 400 và yêu cầu khi bận trả 409. Với ảnh gây lỗi số học, dịch vụ trả 503, gỡ hook, dọn ảnh tạm và nhả khóa; yêu cầu control sau đó vẫn thành công. Chuỗi kiểm M0, M1 và LiveService gồm chín yêu cầu, trong đó ba lỗi được chặn. Đây là nghiệm thu kỹ thuật, không phải điểm chất lượng câu trả lời.

Ngày 7/11/2026, web dùng M1 checkpoint-3683 trên T4. Ba ảnh validation chọn trước khi chạy trả “bò”, “lướt sóng” và “không”, trong 7,09, 3,74 và 3,81 giây. Web giữ ảnh và câu hỏi sau mất kết nối. Lượt gửi lại sau khi nối mạng mất 3,31 giây và lượt sau khởi động lại backend mất 5,45 giây. Cả hai trả cùng đầu ra đã lưu. Bằng chứng kiểm chức năng nằm trong gói demo_acceptance_20261107.zip.

Từ lúc bắt đầu khởi động đến khi backend sẵn sàng mất 119,21 và 44,06 giây ở hai lần chạy ngày 7/11. Mốc này bao gồm cả chuẩn bị tiến trình và nạp mô hình. Web chạy trong phiên GPU Colab. Khi mất phiên, có thể dùng chế độ replay để trình bày các ví dụ đã lưu hoặc khởi động lại backend để hỏi ảnh mới.

Ngày 14/11, web M1 trên T4 chạy lại ba ca cố định về mèo, thìa và tên lửa. Thời gian suy luận lần lượt là 6,38, 2,73 và 3,63 giây. Sau khi dừng và khởi động lại backend, web giữ ảnh và câu hỏi. Gửi lại câu hỏi về tên lửa trả cùng đầu ra sau 4,73 giây. Lời giải thích về thìa chủ yếu lặp đáp án. Ca tên lửa mô tả hình dạng chưa chính xác. [Hồ sơ kiểm chức năng](../../artifacts/demo_acceptance_20261114/README.md).

### 7.3 Hồ sơ tái lập

| Hồ sơ | Vị trí trong dự án |
|---|---|
| Dữ liệu và split | docs/data_card.md và docs/data_protocol.md |
| Bộ preference chính | data/preferences/vivqax_m1_3683_v2/frozen_1000_reviewed_20261015 |
| Kế hoạch ba seed | configs/experiments/preference_study_v2.yaml |
| Validation ba seed | reports/generated/preference_validation_three_seeds_20261020 |
| Test gốc và bản tính lại | artifacts/final_test_20261031 |
| Kiểm guard và demo mới | artifacts/gpu_guard_execution_20261031 |
| Kiểm số liệu của bản thảo | artifacts/report_update_20261101 |

Benchmark cuối dùng source source_20261030_091738_603939. Bản demo có guard dùng source_20261031_130609_290375. Khi tính lại benchmark, cần nạp đúng source được plan ghim và kiểm vị trí module đã import. Bản guard mới không được dùng để âm thầm thay prediction cũ. Hướng dẫn thực hiện ở docs/reproduction.md.

Notebook đã thực thi, checkpoint, prediction và source release được giữ nguyên. Bản tổng hợp ngày 1/11 kiểm lại đủ 15.744 prediction, trung bình các metric, SD giữa seed, CI đã lưu và các hash đầu vào. Bảng và hình trong báo cáo được sinh từ dữ liệu đã kiểm, không nhập tay điểm hoặc bù số còn thiếu.

<!-- pagebreak -->

## 8. Thảo luận và công việc còn lại

### 8.1 Kết luận được dữ liệu hỗ trợ

Trong cùng backbone và ngân sách đã chốt, DPO cho lời giải thích gần tham chiếu hơn so với SFT bổ sung, nhưng giảm độ khớp đáp án trên test. Hai nhánh bổ sung đều thấp hơn M1 về tương đồng giải thích. Vì vậy, kết quả chưa chứng minh rằng chỉ bổ sung học preference trên bộ cặp này đã tốt hơn mô hình SFT ban đầu.

Kết quả bất lợi là một phần của nghiên cứu có đối chứng. Không tăng epoch, đổi seed hoặc chọn lại learning rate theo bảng test để tìm điểm thuận lợi hơn. Cấu hình LR thấp chỉ được báo như đối chứng validation riêng đã làm.

### 8.2 Các giới hạn

Thực nghiệm dùng một backbone và ba seed của hai nhánh từ cùng M1. Biến động qua ba seed không bao quát mọi cách khởi tạo hoặc mọi mô hình nền. Bộ cặp có 1.000 ảnh train, phần lớn rejected là tổng hợp và toàn bộ chosen được xây dựng trong quy trình tạo cặp. Sàng lọc chỉ đọc chữ đạt trên ngẫu nhiên; chưa có xác minh nhãn độc lập bởi người. Những yếu tố này có thể ảnh hưởng kết quả, nhưng chưa có đối chứng đủ để quy nguyên nhân riêng cho từng yếu tố.

Tham chiếu có nguồn dịch và có thể nhiễu. EM phụ thuộc từ vựng; ROUGE-L và BERTScore không kiểm trực tiếp bằng chứng trong ảnh. Đối chứng đổi ảnh đo độ nhạy đầu ra, không xác nhận từng chi tiết giải thích. Chưa có nhãn người hoàn chỉnh trên test, nên chưa trả lời được chỉ số chính về mức hỗ trợ theo ảnh.

Tách ảnh giữa train, validation và test không loại trừ ảnh COCO từng có trong tiền huấn luyện backbone. Một ca lỗi số học xuất hiện ở cả tám identity; ca này vẫn được giữ trong mẫu số. Guard đã chặn lỗi an toàn, còn nguyên nhân gốc chưa được sửa. Demo có xử lý lỗi và vài ảnh ngoài dữ liệu, chưa phải đánh giá khái quát ngoài miền.

### 8.3 Việc cần hoàn tất trước khi nộp

Hoàn tất luyện tiêu chí và chấm mù bởi người trên gói đã khóa, lưu nhãn thật rồi tính mức hỗ trợ, chi tiết không được ảnh chứng minh và bất định ghép cặp. Chỉ tính mức đồng thuận khi có ít nhất hai lượt chấm độc lập. Không lấy bản rà máy làm nhãn người hoặc sửa tiêu chí theo kết quả test.

Sau đó bổ sung kết quả chấm vào mục 6, cùng ví dụ theo ID và phân tích trường hợp được hoặc mất. Chuẩn hóa bìa, mục lục, trích dẫn và định dạng theo mẫu của trường; chuẩn bị slide và kịch bản demo gồm cả ca lỗi. Các bảng tự động đã có không cần huấn luyện lại để hoàn tất các việc này.

### 8.4 Kết luận ở thời điểm bản thảo

Đồ án đã có pipeline dữ liệu tách ảnh, M1 học đủ train một epoch, nghiên cứu SFT và DPO trên 1.000 cặp với ba seed, bảng validation và test, đối chứng đổi ảnh và LR, cùng demo M1 chạy thật trên GPU. Kết quả hiện tại xác lập sự đánh đổi giữa tương đồng giải thích và đáp án trong thiết lập đã đo. Kết luận về hỗ trợ từ ảnh cần chờ phần đánh giá còn thiếu; không suy ra từ loss giảm, số test code hoặc riêng BERTScore.

<!-- pagebreak -->

## Tài liệu tham khảo

[1] Bai và cộng sự. Qwen2.5-VL Technical Report, 2025. <https://arxiv.org/abs/2502.13923>

[2] e-ViL: A Dataset and Benchmark for Natural Language Explanations in Vision-Language Tasks, 2021. <https://arxiv.org/abs/2105.03761>

[3] Hu và cộng sự. LoRA: Low-Rank Adaptation of Large Language Models, 2021. <https://arxiv.org/abs/2106.09685>

[4] Dettmers và cộng sự. QLoRA: Efficient Finetuning of Quantized LLMs, 2023. <https://arxiv.org/abs/2305.14314>

[5] Rafailov và cộng sự. Direct Preference Optimization: Your Language Model is Secretly a Reward Model, 2023. <https://arxiv.org/abs/2305.18290>

[6] Repository tác giả ViVQA-X; An Automated Pipeline for Constructing a Vietnamese VQA-NLE Dataset, ICISN 2025. <https://github.com/duongtruongbinh/ViVQA-X> — bài báo: <https://link.springer.com/chapter/10.1007/978-981-95-1746-6_18>

[7] Aligning Modalities in Vision Large Language Models via Preference Fine-tuning, 2024. <https://arxiv.org/abs/2402.11411>

[8] mDPO: Conditional Preference Optimization for Multimodal Large Language Models, 2024. <https://arxiv.org/abs/2406.11839>

Nguồn chính thức được đối chiếu lại ngày 1/11/2026. Nội dung phương pháp và kết quả riêng của đồ án được đối chiếu thêm với cấu hình, run report và TIEN_DO.md trong repository. Không lấy bảng điểm của công trình khác làm kết quả đã chạy của dự án.

## Ghi chú hoàn thiện bản nộp

Bản này tiếp tục cấu trúc bản thảo ngày 14/10 và cập nhật dữ liệu thực nghiệm, không thay mẫu Word của trường. Thông tin sinh viên, giảng viên, bìa và quy định trình bày sẽ điền theo mẫu được cung cấp. Mục chấm theo ảnh được giữ đúng trạng thái chưa hoàn tất; không coi bản thảo là báo cáo đã nghiệm thu toàn bộ.
