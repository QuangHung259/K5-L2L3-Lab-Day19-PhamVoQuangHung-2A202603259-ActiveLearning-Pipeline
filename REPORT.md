# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, pretrain COCO). Dùng cùng weight và cùng cấu hình cho mọi vòng: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test lấy từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 109 box: `car` 84, `truck` 12, `pedestrian` 13. Test được chốt ở commit `2c3afd5` trước khi chạy baseline.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. Công cụ chọn ảnh trải đều các đoạn ghi trong pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh, hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: tập train đầu tiên nên phủ nhiều bối cảnh (đường phố, ngã tư, ngược sáng, bãi đỗ) thay vì dồn vào một đoạn ghi, để model có điểm xuất phát chung trước khi active learning bắt đầu chọn ảnh khó. Nhãn vòng 0 có 45 box: `car` 34, `truck` 5, `pedestrian` 6.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài [guideline](docs/GUIDELINE.md). Các trường hợp khó đều xử lý theo bảng mục 3 của guideline: pickup có giá chở đồ hoặc thùng chuyên dụng cao (ví dụ d19_272) gán `truck`; xe buýt và xe shuttle (ví dụ d19_084) bỏ, không đổi thành `truck`; người đứng sát xe đỗ vẫn gán `pedestrian` nếu thấy thân người.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.685 | 0.816 | 0.734 | 0.773 | 0.854 | 0.330 | 0.870 |
| round0 | 20 | 0.692 | 0.885 | 0.780 | 0.829 | 0.932 | 0.408 | 0.737 |
| round1 | 35 | 0.716 | 0.853 | 0.798 | 0.825 | 0.927 | 0.514 | 0.707 |
| round2 | 50 | 0.723 | 0.865 | 0.826 | 0.845 | 0.926 | 0.434 | 0.809 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 52 / 3 / 0 / 13 / 5 | `d19_243` (uncertainty 0,905, 7 box ở conf ≥ 0,05): ảnh ngược sáng lúc hoàng hôn, các xe ở xa nhỏ và tối, nhiều cột đèn và biển báo dễ nhầm. `d19_167` (0,880) cũng có nhiều xe nhỏ ở xa. Model cho độ tin cậy quanh 0,5 với các vật nhỏ, thiếu sáng. |
| round2 | 15 / 15 | 45 / 2 / 0 / 0 / 2 | `d19_237` (uncertainty 0,906, 7 box): ngược sáng, bóng cây đổ đậm trên mặt đường, dãy xe đỗ xa ở bên trái và một pickup bị cây che bên phải. `d19_121` (0,790): ít box nhưng các box đều ở mức tin cậy trung bình. |

Ở vòng 3, model đã chọn 15 ảnh (`selections/round3.txt`), nhưng tôi dừng sau vòng 2 (xem mục 5).

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,685 (baseline) lên 0,723 ở round2 (+0,038). `car`: 0,854 → 0,926 (+0,072), recall 0,80 → 0,93. `truck`: 0,330 → 0,434 (+0,104), cao nhất ở round1 với 0,514. `pedestrian`: 0,870 → 0,809 (−0,061). AP50 của lớp này giảm mạnh ở round0 (0,737) và round1 (0,707), rồi hồi phục ở round2 nhưng vẫn thấp hơn baseline.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `car` cải thiện ổn định nhất, vì đây là lớp chiếm đa số nhãn train (34 + 58 + 45 = 137 box) và có 84 box trong test, nên số đo cũng ổn định. `truck` tăng nhiều nhất theo số tuyệt đối nhưng vẫn là lớp kém nhất: cả tập train chỉ có 12 box truck (5 + 6 + 1), và test chỉ có 12 box nên mỗi box đúng hay sai làm AP thay đổi khoảng 0,08, giải thích việc AP truck dao động 0,514 → 0,434 giữa round1 và round2. `pedestrian` là lớp duy nhất giảm so với baseline: tập train chỉ có 11 box người (6 + 4 + 1), ít hơn nhiều so với dữ liệu COCO của baseline, nên fine-tune làm model mất bớt khả năng phát hiện người.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót* (round2 có FN = 19: car 6, truck 7, pedestrian 6): `d19_024` (ô trên cùng bên trái của `results/round2/preview.jpg`) có một người đứng sát mép trái ảnh, box cao 19 px, có box xanh nhưng không có box đỏ nào. Giả thuyết: người rất nhỏ, chỉ hơn ngưỡng 16 px, đứng trong vùng tối dưới bóng cây; tập train chỉ có 11 box người nên model không đủ tự tin để vượt ngưỡng 0,25. Lỗi tương tự có ở `d19_084` (không nằm trong preview, tra trong `test_predictions.csv`): bỏ sót 2 người cao 25 px và 17 px đứng cạnh xe buýt.
  - *Nhận nhầm* (round2 có FP = 14: car 10, truck 2, pedestrian 2): `d19_253` (ô dưới cùng bên phải của preview) có box đỏ `pedestrian 0.65` trên người **đang đạp xe đạp** ở mép phải ảnh, chỗ này không có box xanh. Theo guideline, người đang ngồi trên xe đạp không gán `pedestrian`. Giả thuyết: weight COCO học lớp `person` cho mọi người, kể cả người đi xe đạp, và vài chục box `pedestrian` trong tập train chưa đủ để model học quy ước hẹp hơn này. Ngoài ra, cũng trong `d19_024`, 2 truck nhỏ (xe van chở hàng bên trái) bị dự đoán thành `car` (conf 0,83 và 0,68, IoU 0,92 và 0,95 với box truck): model nhận ra có xe nhưng sai lớp, vì cả tập train chỉ có 12 box truck.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn). Model chọn ảnh tập trung vào ít đoạn hơn: round1 chỉ từ R07 (5), R01 (4), R08 (3), R03 (3); round2 nghiêng về R03 (5). Đó là những ảnh có nhiều xe nhỏ, ngược sáng, bóng đổ, nơi model phân vân. Hiệu quả thể hiện ở thống kê chỉnh sửa: round1 tôi phải thêm 13 box và xóa 5 box (model sót nhiều), còn round2 chỉ chỉnh 2 và xóa 2 trên 49 box gợi ý. Hạn chế: ảnh model chọn chủ yếu chứa `car` (round2 có 45/47 box là car), nên active learning theo độ bất định không tự bù được lớp hiếm `truck` và `pedestrian`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ gồm R04, R05, R06, là các đoạn ghi không có trong pool train, nên kết quả đo khả năng tổng quát sang đoạn ghi mới nhưng chỉ đại diện cho ba bối cảnh. Với 12 box truck và 13 box người, một box đúng hay sai làm AP của lớp thay đổi khoảng 0,08, nên các chênh lệch nhỏ như +0,007 mAP (baseline → round0) hay truck 0,514 → 0,434 nằm trong mức nhiễu, chưa đủ để kết luận vòng nào tốt hơn. Mỗi phase chỉ train một lần với một seed, nên chưa đo được độ dao động giữa các lần train.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 (50 ảnh train) theo phạm vi tính điểm của bài và thời gian lab. Nếu có thêm hai giờ: (1) làm round3 với 15 ảnh model đã chọn; (2) bổ sung có chủ đích ảnh có `truck` và `pedestrian` từ pool, vì chọn theo độ bất định chủ yếu trả về ảnh có xe con; (3) train lại mỗi phase với vài seed để xem chênh lệch mAP có vượt mức nhiễu không; (4) thử `yolo26s.pt` như một thí nghiệm riêng, không dùng điểm test để chọn cấu hình.
