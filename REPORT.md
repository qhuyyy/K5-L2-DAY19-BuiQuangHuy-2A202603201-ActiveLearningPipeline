# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng cho mọi vòng. Train trên Colab, Ultralytics 8.4.215.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 109 box: 87 `car`, 11 `truck`, 11 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng danh sách do `al.py init --seed 42` (seed mặc định trong README) tạo ra. Danh sách trải đều bảy đoạn ghi của pool, mỗi đoạn 2–3 ảnh. Tôi chưa xem ảnh trước khi chốt danh sách và không đổi ảnh nào.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Xe kéo nhìn qua khung lưới của rơ-moóc (`d19_007`, `d19_047`, `d19_029`, `d19_264`, `d19_113`): tôi nhận ra xe tải nên gán `truck` cho phần xe kéo, không gán rơ-moóc.
  - Xe camping tự chạy (motorhome/RV), ví dụ ở bên phải `d19_272`: gán `truck`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.571 | 0.776 | 0.697 | 0.734 | 0.808 | 0.111 | 0.794 |
| round0 | 20 | 0.647 | 0.798 | 0.761 | 0.779 | 0.870 | 0.307 | 0.765 |
| round1 | 35 | 0.663 | 0.882 | 0.752 | 0.812 | 0.883 | 0.349 | 0.756 |
| round2 | 50 | 0.663 | 0.842 | 0.780 | 0.810 | 0.883 | 0.355 | 0.752 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 39 / 17 / 4 / 10 / 11 | `d19_239` (bất định 0,954, cao nhất vòng). Giả thuyết: nhóm xe bên phải chồng lên nhau. Tôi không chắc còn nguyên nhân nào khác. |
| round2 | 15/15 | 23 / 22 / 0 / 14 / 5 | `d19_207` (bất định 0,846, cao nhất vòng). Giả thuyết: vật bị cắt, bị che và nhỏ. Chạy lại model vòng 1 cho thấy ba box bất định nhất là xe nhỏ giữa đường (cao 17 px, độ tin cậy 0,447), xe trắng bị bụi cây che (phần nhìn thấy khoảng 10 px, dưới ngưỡng 16 px, 0,447) và minivan bị cột đèn che một phần (0,626). Xe bị cắt ở mép trái ít bất định hơn (0,762) và không nằm trong ba box tính điểm. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau vòng 2, mAP50 tăng từ 0,571 lên 0,663. Theo lớp: `car` 0,808 → 0,883, `truck` 0,111 → 0,355, `pedestrian` 0,794 → 0,752. Model tốt hơn baseline, nhưng test quá nhỏ để kết luận mạnh. Phần lớn mức tăng đến ở vòng 0 (0,647). Vòng 1 và vòng 2 cùng đạt 0,663.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` tăng AP50 nhiều nhất (+0,244) nhưng vẫn thấp nhất (0,355): ở ngưỡng tin cậy 0,25, model vẫn chỉ tìm đúng 3/11 xe, như baseline. Một phần AP50 của lớp này bị ảnh hưởng bởi lỗi nhãn test nêu ở mục 5. `pedestrian` là lớp duy nhất giảm (−0,042). Giả thuyết của tôi là dao động do test nhỏ, chỉ có 11 người: số người tìm đúng là 7 ở baseline và 6 ở vòng 2.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi), lấy từ model vòng 2
  - Bỏ sót: `d19_266`, sót ba `pedestrian` và một `car`. Giả thuyết: vật quá nhỏ. Chiều cao nhãn của ba người là khoảng 41, 39 và 16 px, của xe là 29 px, nên kích thước có thể chưa giải thích hết.
  - Nhận nhầm: `d19_253`, báo `pedestrian` (độ tin cậy 0,50) cho người đang đi xe đạp, trường hợp guideline không gán. Giả thuyết: dáng người trên xe đạp giống người đi bộ.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Nhìn bằng mắt, tôi không thấy khác rõ. Số liệu thì có khác: vòng 0 có trung bình 2,5 box mỗi ảnh, vòng 1 là 4,7 và vòng 2 là 3,9. Vòng 0 trải đều bảy đoạn ghi, còn model dồn vào một số đoạn: vòng 1 có 5 ảnh R08 và 4 ảnh R07, vòng 2 có 5 ảnh R03.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 11 `truck` và 11 `pedestrian` từ ba đoạn ghi, nên đúng hay sai thêm một vật cũng làm chỉ số của hai lớp này đổi nhiều. Tôi không suy rộng kết quả sang cảnh khác. Sau khi có kết quả, tôi còn phát hiện nhãn test có lỗi: xe con bị gán `truck` (`d19_168`, `d19_253`, `d19_272`) và pickup lắp thùng chuyên dụng bị gán `car` (`d19_070`, `d19_272`). Tôi giữ nguyên test theo quy tắc. Vì vậy AP50 `truck` không đáng tin, và AP50 `car` cũng bị ảnh hưởng.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2, sau khi hoàn thành các vòng bắt buộc. Nếu có thêm hai giờ, tôi sẽ soát lại nhãn train, làm một bộ test mới kỹ hơn, rồi chọn và gán thêm ảnh có `truck` và `pedestrian`.
- **Việc dùng AI:** Tôi dùng Claude Code để chạy công cụ trên laptop, commit và push, rà nhãn train rồi chỉ ra lỗi để tôi tự sửa, và phát hiện lỗi nhãn test sau khi đã có kết quả. Claude cũng trích số liệu và soạn câu chữ báo cáo từ các lựa chọn của tôi trong những phương án Claude đưa ra. Tôi tự gán và duyệt nhãn.
