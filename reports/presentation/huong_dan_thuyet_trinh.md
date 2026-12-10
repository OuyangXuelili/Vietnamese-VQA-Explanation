# Hướng dẫn trình bày đồ án

Đề tài nghiên cứu cải thiện chất lượng lời giải thích trong hỏi đáp hình ảnh
tiếng Việt. Phần trình bày cần giải thích vì sao xây bộ cặp, vì sao so sánh
SFT với DPO và kết quả giúp hiểu điều gì về mô hình. Bản hướng dẫn này dùng
cùng [14 slide hiện có](vqa_research_20261118.pptx).

## Nội dung cần nắm

Hệ thống nhận một ảnh và câu hỏi tiếng Việt, trả đáp án cùng lời giải thích.
Đáp án đúng và giải thích có căn cứ là hai yêu cầu riêng. Ví dụ, mô hình có
thể trả đúng tên thương hiệu nhưng giải thích chỉ nói có một biển quảng cáo,
chưa chỉ ra chữ nào cho biết thương hiệu đó.

Câu hỏi nghiên cứu là: từ cùng mô hình đã tinh chỉnh M1 và cùng tập phản hồi
được ưu tiên, học bằng DPO thay đổi chất lượng giải thích và đáp án ra sao
so với học SFT bổ sung? Các kết quả được đo trên một backbone và một bộ dữ
liệu cụ thể. Những gì chưa đo vẫn giữ trong phần giới hạn.

| Nội dung | Công việc của đồ án | Phần kế thừa |
|---|---|---|
| Dữ liệu | Kiểm split theo ảnh; xây 1.000 cặp phản hồi có truy vết | ViVQA-X và ảnh COCO |
| Thực nghiệm | M1, hai nhánh M2/M3 và ba seed; cùng dữ liệu được ưu tiên | Qwen2.5-VL-3B, QLoRA, SFT và DPO |
| Phân tích | Chênh lệch ghép cặp, đối chứng đổi ảnh, LR, M4 và các ca lỗi | EM, Token F1, ROUGE-L, BERTScore, bootstrap |
| Sản phẩm | Web hỏi ảnh mới, kiểm đầu vào, xử lý lỗi và phục hồi giao diện | FastAPI, HTML, CSS và JavaScript |

Đóng góp thực nghiệm là phép so sánh có kiểm soát và kết quả về sự đánh đổi.
Không tuyên bố tạo thuật toán DPO mới hoặc chứng minh mô hình luôn giải thích đúng.

## Trình bày theo slide

Khung chín phút dưới đây theo kịch bản hiện có. Khi tập, dùng đồng hồ và
điều chỉnh theo thời lượng khoa quy định. Các đoạn lời nói là gợi ý để hiểu
và diễn đạt lại bằng lời của người trình bày.

### Slide 1 và 2 trong 55 giây

“Đề tài của nhóm nghiên cứu hỏi đáp hình ảnh tiếng Việt có lời giải thích.
Một câu trả lời ngắn chưa cho biết mô hình dựa vào đâu. Nhóm khảo sát cách
học từ hai phản hồi được ưu tiên khác nhau, để xem mô hình có đưa ra căn cứ
phù hợp hơn không và độ chính xác đáp án có bị ảnh hưởng không.”

Nêu một tình huống sử dụng: người dùng tải ảnh, hỏi về một chi tiết rồi
đối chiếu câu trả lời và lời giải thích với ảnh. Đây là hướng tra cứu và
rà dữ liệu; hiệu quả trên kho ảnh của đơn vị sử dụng cần đo riêng.

### Slide 3 và 4 trong 75 giây

“ViVQA-X cung cấp câu hỏi, đáp án và giải thích tiếng Việt. Nhóm kiểm lại
split và loại 52 câu validation thuộc 48 ảnh trùng test. Bộ thực nghiệm
có 29.459 câu train, 1.407 validation và 1.968 test.”

Giải thích vai trò từng tập: train để học, validation để chọn cấu hình và
phân tích trước khi mở test, test để báo kết quả cuối. Tách theo ảnh giúp
tránh cùng một ảnh xuất hiện ở cả validation và test; vẫn chưa biết ảnh
đó có từng xuất hiện trong tiền huấn luyện của Qwen hay không.

“M0 là Qwen gốc. M1 học đáp án và giải thích trên toàn bộ train. Từ đúng
M1 đó, M2 học thêm các phản hồi được ưu tiên bằng SFT, còn M3 học cặp
chosen/rejected bằng DPO.” Bốn tên này chỉ bốn cấu hình trên cùng backbone.

### Slide 5 và 6 trong 70 giây

“M1 chạy một epoch, tương ứng 3.683 lần cập nhật. M2 và M3 dùng 1.000 cặp,
ba epoch và 375 lần cập nhật cho mỗi seed. Mỗi lượt đều nạp lại cùng M1.
Ba seed 42, 43, 44 thay đổi ngẫu nhiên của lượt học để đo độ dao động.”

Chosen và rejected giữ cùng đáp án, khác ở chất lượng giải thích. M2 cho
biết tác động khi chỉ học chosen; M3 khai thác thêm phản hồi kém được ưu
tiên thấp hơn. Cùng số update chưa đồng nghĩa cùng thời gian hay chi phí:
DPO còn cần tính trên cả hai phản hồi và mô hình tham chiếu.

Nêu rõ nguồn dữ liệu: 992 rejected được tạo lỗi có kiểm soát, tám rejected
là đầu ra M1 nguyên văn. Toàn bộ chosen được xây trong quy trình tạo cặp.
Điểm sàng lọc chỉ đọc chữ 62,55% gợi ý rủi ro mô hình học dấu hiệu câu chữ.

### Slide 7 trong 40 giây

“Nhóm đo EM và Token F1 cho đáp án, ROUGE-L và BERTScore cho giải thích.
Test có tám lượt: M0, M1 và sáu lượt M2/M3 qua ba seed. Mỗi lượt giữ đủ
1.968 câu, kể cả câu lỗi. Khoảng tin cậy được lấy mẫu lại theo ảnh.”

Giải thích ngắn: EM yêu cầu đáp án khớp sau chuẩn hóa. Token F1 cho điểm
theo từ chung. Hai chỉ số giải thích so với văn bản tham chiếu, nên cần
đọc cùng phân tích theo ảnh. Bản rà phụ trợ đã có 800 đầu ra; hai lượt
chấm người độc lập chưa hoàn tất.

### Slide 8 đến 10 trong 90 giây

“M2 đạt trung bình 70,33 điểm EM, M3 đạt 67,72. Chênh lệch là giảm 2,61
điểm. Với BERTScore, M3 tăng 2,60 điểm so với M2. Cả ba seed đều có cùng
hướng giảm EM và tăng BERTScore; M1 vẫn dẫn về tương đồng giải thích.”

Chỉ vào bảng CI của từng seed. Khoảng CI cho EM nằm dưới 0 và BERTScore
nằm trên 0 trong các phép so sánh này. Chưa suy rộng thành kết luận cho
mọi backbone hoặc mọi bộ dữ liệu.

“Kết quả trả lời được phần đánh đổi: học DPO ở thiết lập này giúp văn bản
giải thích gần tham chiếu hơn đối chứng SFT bổ sung, đồng thời giảm độ khớp
đáp án. Để biết lời giải thích có căn cứ trong ảnh hơn hay không, cần thêm
đánh giá trực tiếp.”

### Slide 11 và 12 trong 70 giây

“Đối chứng đổi ảnh giữ câu hỏi và thay ảnh. EM giảm khoảng 52 điểm ở cả ba
nhánh đã đo trên validation. Điều đó cho thấy đầu ra nhạy với ảnh; chưa
chứng minh từng câu giải thích đều có căn cứ.”

Đối chứng LR 5e-6 kiểm độ nhạy với learning rate ở một seed. Kết quả này
giữ riêng, không thay cấu hình nghiên cứu chính sau khi xem test.

“M4 thêm NLL trên token đáp án vào DPO để thử hạn chế suy giảm đáp án.
Trên validation một seed, BERTScore tăng 0,53 điểm, còn EM chênh −0,07
điểm với CI chứa 0. Chưa có bằng chứng M4 đạt mục tiêu giữ đáp án.”

M3 mất khớp nhiều câu hơn số khớp thêm và sinh giải thích dài hơn M2.
Độ dài chưa được kiểm soát riêng, nên không quy hết mức tăng điểm văn bản
cho chất lượng nội dung.

### Slide 13 trong 80 giây

Thao tác: mở web live, tải ảnh, nhập câu hỏi về chi tiết nhìn thấy được,
gửi yêu cầu và chỉ ra đáp án cùng câu giải thích. Giữ đầu ra gốc nếu sai.

“Demo dùng M1 đã chọn từ validation. Backend chạy Qwen và adapter trên
T4; trình duyệt gửi ảnh và câu hỏi đến FastAPI. Local có thể mở giao diện
hoặc xem lại; hỏi ảnh mới cần backend GPU.”

“Web FP32 đã qua 32 ca validation ngoài gallery. Trung vị suy luận 3,52
giây, p95 4,42 giây, VRAM đỉnh 6,63 GiB. Số này không gồm nạp mô hình.
Trọng số vẫn NF4 4-bit; FP32 nói về độ chính xác tính toán.”

Nếu mất GPU hoặc mạng, chuyển sang minh chứng đã lưu và nói rõ đang xem
lại. Mở đầu ra có sẵn không chứng minh backend đang online. Chỉ nói đã
khôi phục khi gửi được một yêu cầu mới thành công.

### Slide 14 trong 60 giây

“Nhóm đã xây bộ cặp có truy vết, thực hiện so sánh SFT–DPO qua ba seed và
tạo web hỏi ảnh mới. Kết quả chỉ ra sự đánh đổi giữa tương đồng giải thích
và độ khớp đáp án. Bản rà 200 ảnh cho chênh hỗ trợ M3−M2 là +0,015 trên
thang 0–2, CI từ −0,080 đến +0,110. Khoảng này chứa 0 và dựa trên nhãn
phụ trợ, nên chưa xác nhận lợi thế về hỗ trợ từ ảnh.”

Nêu phần tiếp theo theo hai nhánh: hoàn tất nhãn độc lập để củng cố kết
luận nghiên cứu; nghiệm thu môi trường GPU riêng nếu cần web hoạt động
thường xuyên. M4 giữ ở mức thăm dò, mọi thiết kế mới cần tập đánh giá mới.

## Ví dụ để giải thích khi hội đồng hỏi

### Cùng đáp án đúng nhưng khác mức đầy đủ của giải thích

Trong báo cáo mục 4.5.1, câu 500940001 hỏi loại kem đánh răng được quảng cáo.
M0 và M1 đều trả Colgate. Giải thích M1 chỉ nói có biển quảng cáo phía sau
tàu, bỏ chi tiết chữ Colgate cần cho kết luận. Ví dụ này giúp phân biệt
EM của đáp án và bằng chứng trong lời giải thích. Đây là phân tích một ca,
không thay điểm toàn tập.

### Điểm trung bình tăng vẫn còn lỗi nhận diện

Mục 4.5.2, câu 569450005 hỏi có phải bếp gas không. Ảnh có cuộn dây điện,
tham chiếu là “không”, còn M1 trả “đúng” rồi giải thích “nó có bếp gas”.
Nêu cả lỗi đáp án và việc giải thích lặp kết luận, không đưa căn cứ phù hợp.

### EM có thể phạt cách nói cùng nghĩa

Mục 4.5.3, câu 143644002 có đáp án tham chiếu “có”, M1 trả “đúng”. Hai từ
đều khẳng định nhưng EM không đồng nhất chúng. Giới hạn này đã được báo,
không sửa quy tắc chấm sau khi thấy test để nâng điểm.

## Các thuật ngữ cần giải thích được

| Thuật ngữ | Cách hiểu trong đồ án |
|---|---|
| Epoch | Một lượt đi qua dữ liệu train. Một epoch M1 và một epoch M2 có số mẫu khác nhau. |
| Update | Một lần optimizer cập nhật tham số sau tích lũy gradient. |
| Seed train | Giá trị điều khiển ngẫu nhiên trong lượt huấn luyện, chủ yếu thứ tự dữ liệu ở thiết lập này. |
| Seed lấy mẫu | Giá trị giúp chọn lại đúng bộ ảnh đánh giá, không tạo mô hình mới. |
| SD qua seed | Mức dao động giữa ba lượt M2 hoặc M3, đều từ cùng một M1. |
| CI theo ảnh | Bất định do bộ ảnh được lấy mẫu lại; không thay độ dao động khi huấn luyện lại M1. |
| Adapter | Phần tham số LoRA được học và lưu riêng, dùng cùng backbone đã ghim. |
| Grounding | Mức độ nội dung đầu ra có căn cứ trong ảnh. Điểm gần văn bản tham chiếu chưa đo đủ điều này. |
| Deploy | Đưa backend và tài nguyên lên môi trường chạy để người dùng truy cập web. |

## Các câu hỏi cần chuẩn bị

**Đề tài có gì ngoài gọi mô hình có sẵn?**

Phần việc gồm kiểm dữ liệu, thiết kế cặp, huấn luyện, đặt đối chứng,
đo ba seed, phân tích lỗi và kiểm hệ thống thật. Giá trị nghiên cứu nằm
ở cách đặt và kiểm câu hỏi SFT–DPO trên tiếng Việt. Backbone và thuật toán
gốc được dẫn nguồn.

**Vì sao một epoch M1 và có nên train thêm?**

Đó là ngân sách đã thực hiện và checkpoint chọn từ validation trước test.
Chưa có đối chứng số epoch để gọi là tối ưu. Train thêm bây giờ tạo một
baseline mới, cần đánh giá lại các phép so sánh phụ thuộc; không tự làm
để lấp thời gian hoặc hứa tăng điểm.

**DPO không tốt hơn thì đề tài có thất bại không?**

Kết quả hiện có mô tả được mức đánh đổi và giới hạn trong thiết lập đã
khảo sát. Câu hỏi về hỗ trợ từ ảnh còn thiếu bằng chứng độc lập. Không
biến kết quả bất lợi thành tuyên bố cải thiện chung, cũng không suy một
thiết lập thành DPO luôn kém.

**Có hai người chấm chưa?**

Bản rà phụ trợ có đủ 800 đầu ra và ghi chú để kiểm lại. Chưa có hai bộ
nhãn người độc lập đã xuất, nên chưa báo độ đồng thuận. Nếu một người
đọc và sửa dựa trên gợi ý đã có, cần mô tả đó là một lượt kiểm có trợ giúp,
không tính thành hai lượt độc lập. Lặp lại cùng một lượt không làm tăng
số người chấm.

**Tại sao demo dùng M1 thay vì M3 hoặc M4?**

M1 là baseline đã chọn từ validation, được kiểm bằng các ca suy luận thật.
M3 chưa chứng minh ưu thế tổng thể; M4 mới có validation một seed và EM
chưa cải thiện. Việc dùng M1 cho sản phẩm phù hợp bằng chứng hiện có.

**Áp dụng thực tế ở đâu và còn thiếu gì?**

Hướng sử dụng là hỏi ảnh tự nhiên bằng tiếng Việt, tra cứu chi tiết và
hỗ trợ rà dữ liệu. Một người có thể hỏi về đối tượng, hoạt động hoặc vị
trí, rồi kiểm câu giải thích cạnh ảnh. Chưa có đánh giá người dùng hoặc
thử nghiệm tại đơn vị cụ thể. Muốn triển khai, cần khóa kho ảnh đại diện,
đo đáp án và căn cứ trên kho đó, kiểm thời gian phản hồi và phân loại các
trường hợp phải chuyển cho người kiểm.

## Tập demo và hoàn thiện hồ sơ

1. Mở PDF và PPTX từ bản giải nén trên máy sẽ dùng để bảo vệ; kiểm font,
   bảng, biểu đồ và cách chuyển màn hình. Chạy thử đoạn trình bày có đồng hồ.
2. Trước demo live, nạp đúng source, M1 và profile FP32 theo
   [hướng dẫn demo](../../docs/demo.md). Chờ nạp xong và thử gửi một câu mới.
3. Để sẵn [minh chứng web](../../artifacts/demo_acceptance_20261118/README.md)
   và [bản rà 200 ảnh](../../artifacts/output_review/test_200_20261118/index.html).
4. Cập nhật nhãn độc lập khi có nhãn thật. Thông tin giảng viên, lớp,
   phân công và lịch nộp giữ chờ xác nhận; không tự điền.
5. Dùng [báo cáo chính](../thesis/README.md),
   [bảng test](../thesis/tables/test_metrics.csv) và
   [chênh lệch theo seed](../thesis/tables/paired_deltas.csv) làm nguồn.
   Giữ nguyên output, checkpoint và prediction đã khóa.

Đường dẫn web Colab phụ thuộc runtime. Cấu hình triển khai đã có trong
[hướng dẫn máy chủ](../../docs/deployment.md), còn thiếu nghiệm thu GPU
độc lập trước khi bàn giao dịch vụ hoạt động thường xuyên.

## Điều kiện hoàn tất đồ án

| Việc | Hiện trạng | Cần hoàn tất |
|---|---|---|
| Huấn luyện và bảng tự động | Đủ M1, M2/M3 ba seed và M4 validation một seed | Giữ phiên bản đã khóa, dùng đúng mẫu số và kết luận |
| Rà theo ảnh | Có 800 đánh giá phụ trợ trên 200 ảnh | Kiểm lại các ca cần dùng khi trình bày; phần này không tạo thêm người chấm |
| Nhãn độc lập | Chưa có hai file hợp lệ | Thu nhãn theo gói đã khóa; nếu chưa có thì giữ kết luận hỗ trợ từ ảnh chưa xác nhận |
| Báo cáo và slide | Có bản xuất và minh chứng | Điền hành chính khi đã xác nhận, mở thử trên máy bảo vệ và khóa bản nộp |
| Demo bảo vệ | M1 FP32 đã qua T4, có phương án xem lại | Trước buổi bảo vệ, khởi động GPU và gửi một câu mới; chuẩn bị minh chứng ngoại tuyến |
| Web hoạt động thường xuyên | Có gói triển khai | Chỉ cần máy chủ GPU riêng nếu phạm vi bàn giao yêu cầu dịch vụ liên tục |

Không cần huấn luyện lại chỉ để sắp xếp file hoặc làm rõ báo cáo. Nếu khoa
không yêu cầu web hoạt động liên tục, có thể bảo vệ bằng phiên GPU đã thử
và phương án ngoại tuyến, đồng thời mô tả rõ phạm vi sản phẩm. Việc thiếu
nhãn độc lập giới hạn kết luận nghiên cứu về hỗ trợ từ ảnh; không điền điểm
hoặc độ đồng thuận thay cho dữ liệu chưa có.
