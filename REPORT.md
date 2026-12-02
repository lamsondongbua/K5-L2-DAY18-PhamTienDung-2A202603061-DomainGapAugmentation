# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603061
Link fork GitHub: https://github.com/lamsondongbua/K5-L2-DAY18-PhamTienDung-2A202603061-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4. Máy cá nhân chỉ có CPU nên chỉ dùng để rà nhãn, chạy `labels`, `compare` và `check`.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Lệnh `labels` cho tập so cấu hình `test_real` (24 ảnh): sau rà còn 104 car và 27 person, so với nhãn YOLO26x gán sẵn thì giữ nguyên 128 box, chỉnh 2, thêm 1, xóa 13. Với tập train `real_train` (30 ảnh): còn 136 car và 13 person, giữ nguyên 146 box, chỉnh 0, thêm 3, xóa 31. Ở tập test, các ảnh có thay đổi gồm `r011`, `r014`, `r019`, `r025`, `r027`, `r028`, `r030`, `r031`, `r033`, `r034`; trong đó `r014` mất cả 2 box còn lại. Ở tập train, việc xóa tập trung vào các ảnh nhiều xe như `r047`, `r050`, `r054`, `r056`, `r061`, `r062`, mỗi ảnh bớt 2 box, và hầu hết là `car`.

Lỗi gán nhãn của YOLO26x là gán thừa các vật rất nhỏ hoặc bị che gần hết (theo quy tắc, vật nhỏ hơn khoảng 12×12 pixel thì bỏ) và gán `person` cho người đang đi xe. Trường hợp khó quyết định là `r028`: ảnh có 16 vật xếp sát nhau dọc lề đường, nhiều xe đỗ bị xe khác che một phần, nên khó biết nên giữ hay bỏ phần nhìn thấy nhỏ của từng xe. Tôi chỉ giữ box khi còn nhìn rõ phần thân xe và bỏ các box chỉ còn một góc nhỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 58.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.7 | 61.3 | 36.1 | 79.8 |
| synth_only | 41.2 | 50.3 | 32.2 | 100.0 |

Model `synth_only` đạt 100.0 AP50 trên ảnh synth nhưng chỉ 41.2 trên ảnh thật, nên gap là 100.0 − 41.2 = 58.8 điểm. Precision của nó cao (85.5) trong khi recall thấp (35.9): model ít dự đoán sai nhưng bỏ sót nhiều vật thật. Trong `results/synth_only_misses.jpg`, ảnh `r028` bị bỏ sót nhiều nhất (14 trên 16 vật thật, gồm 4 người). Các xe nhỏ đỗ sát nhau ở xa cùng người đứng gần cây và bóng râm đều có khung đỏ, chỉ chiếc bán tải trắng lớn ở gần được tìm thấy. Ảnh `r032` (10 vật bị sót) và `r020` (9 vật bị sót) cũng mất nhiều vật tương tự.

Một khác biệt rõ giữa hai nguồn ảnh: ảnh thật có cảnh phức tạp, nhiều xe nhỏ chen nhau ở xa, cây cối, bóng đổ và phản chiếu trên kính chắn gió, còn ảnh CARLA sạch hơn, ít vật hơn và lặp lại cùng vài mẫu xe, mẫu người, thậm chí cùng một chiếc xe buýt có chữ CARLA. Model chỉ học từ simulator nên chưa quen với vật nhỏ và bị che như trong ảnh đường thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt dùng 30 ảnh thật (`real` = 1) và seed 0; `imgsz`, số bước và `freeze` là 480, 400 và 10 trừ khi ghi khác. Tôi không dùng `synth.exclude` và chỉ lọc ảnh synthetic ở `thu10` (xem bên dưới); các lượt khác lấy ảnh theo `synth.count`. Sau khi rà lại nhãn, tôi đã chạy lại toàn bộ các lượt trên bộ nhãn cuối cùng, nên mọi số liệu dưới đây dùng cùng một bộ nhãn. Tôi làm theo hai giai đoạn: `thu1` đến `thu5` để tìm số lượng synthetic và loại augmentation, rồi `thu6` đến `thu10` chỉ đổi đúng một yếu tố so với `thu4`, cấu hình tốt nhất của giai đoạn đầu.

**Giai đoạn 1: số lượng synthetic và augmentation**

- **thu1** (giả thuyết: thêm ảnh synth giúp model thấy thêm vật thể). Thêm 200 ảnh mô phỏng. AP50 thật 60.0, tăng 11.3 so với `real_only` (48.7). Person tăng từ 36.1 lên 50.7. Quyết định: thử số lượng synth khác.
- **thu2** (giả thuyết: ít synth hơn có thể ít lệch domain hơn). Giảm xuống 100 ảnh synth. AP50 thật 56.6, thấp hơn `thu1` 3.4 điểm nhưng vẫn cao hơn `real_only` 7.9 điểm. Giả thuyết không đúng: 200 ảnh tốt hơn 100 ảnh.
- **thu3** (giả thuyết: augmentation đơn giản tăng đa dạng). Thêm `fliplr` 0.5 và `hsv_h/s/v` (0.015/0.5/0.4) lên `thu1`. AP50 thật 59.7, gần như bằng `thu1` (thấp hơn 0.3): person tăng (52.5 so với 50.7), car giảm (66.9 so với 69.3), precision tăng lên 74.3. Ảnh `results/thu3_batch.jpg` cho thấy box vẫn khớp người và xe sau lật và đổi màu, nên augmentation đơn giản không làm hỏng nhãn nhưng cũng chưa giúp rõ rệt ở 400 bước.
- **thu5** (giả thuyết: thêm nhiều synth hơn nữa vẫn tăng). Tăng lên 400 ảnh synth, không augment. AP50 thật 59.0, thấp hơn `thu1` 1.0 điểm; precision giảm còn 68.9. Hiệu quả đạt đỉnh quanh 200 ảnh (100 ảnh: 56.6, 200 ảnh: 60.0, 400 ảnh: 59.0). Quyết định: giữ 200 ảnh để thử augmentation nâng cao.
- **thu4** (giả thuyết: dán thêm vật nhỏ và ghép mosaic giúp bắt được vật nhỏ). Thêm `mosaic` 1.0 và `offline` `copies` 1, `paste_car` 1, `paste_person` 1 lên `thu3`, tạo thêm 230 ảnh bản sao. Lượt này đổi nhiều yếu tố cùng lúc nên không tách được tác động riêng. AP50 thật 62.7, hơn `thu3` 3.0 điểm và hơn `thu1` 2.7 điểm. Recall 62.6, precision 68.9. Trong `results/thu4_augmented.jpg`, xe và người dán thêm có kích thước nhỏ, đặt trên mặt đường nên hợp lý. Trong `results/thu4_batch.jpg`, mosaic ghép nhiều lần cùng chiếc xe buýt CARLA và có vài box bị cắt ở mép ảnh ghép, tạo thêm nhiễu nhãn. Quyết định: dùng `thu4` làm cấu hình gốc cho giai đoạn 2.

**Giai đoạn 2: mỗi lượt đổi một yếu tố so với `thu4`**

- **thu6** (giả thuyết: 400 bước chưa đủ cho dữ liệu augment). Tăng `iterations` lên 800. AP50 thật 66.2, hơn `thu4` 3.5 điểm. Person tăng nhiều nhất (53.4 lên 62.0), car giảm nhẹ (71.9 xuống 70.5). Giả thuyết đúng: model cần nhiều bước hơn khi dữ liệu bị biến đổi nhiều.
- **thu7** (giả thuyết: chuyển màu synthetic gần ảnh thật thu hẹp được khác biệt domain). Thêm `offline.style` là `"hist"`, mượn phân bố màu từ ảnh train thật. AP50 thật 59.8, thấp hơn `thu4` 2.9 điểm, precision giảm còn 66.9. Trong `results/thu7_augmented.jpg`, ảnh sau biến đổi bị ám xanh, quá sáng ở vùng đèn và sương, và có nhiễu hạt nên khác ảnh thật hơn là giống. Giả thuyết không đúng: khớp histogram từng kênh làm méo màu thay vì làm ảnh giống thật.
- **thu8** (giả thuyết: vật nhỏ ở xa cần độ phân giải cao hơn). Đổi `imgsz` từ 480 lên 640. AP50 thật 69.5, **cao nhất trong mọi lượt**, hơn `thu4` 6.8 điểm. Cả hai lớp đều tăng (car 77.2, person 61.7) và recall (68.7) lẫn precision (76.3) đều cao nhất trong nhóm cấu hình có augmentation. Giả thuyết đúng, phù hợp với việc ảnh thật có nhiều xe nhỏ ở xa. Chi phí là train lâu hơn.
- **thu9** (giả thuyết: dán nhiều vật nhỏ hơn giúp lớp person). Tăng `paste_car` lên 3 và `paste_person` lên 2. AP50 thật 59.7, thấp hơn `thu4` 3.0 điểm. Trong `results/thu9_augmented.jpg`, xe dán nhìn như một khối bị mờ viền và to hơn xe thật ở cùng vị trí, nên dán nhiều hơn có thể thêm cả vật thể không thật. Giả thuyết không đúng.
- **thu10** (giả thuyết: ảnh thật chủ yếu ban ngày nên bỏ ảnh đêm của synthetic). Đặt `synth.night` là 0 với `count` 200, nghĩa là chọn 200 trong 224 ảnh ban ngày. AP50 thật 60.2, thấp hơn `thu4` 2.5 điểm. Có thể ảnh đêm và mưa vẫn đóng góp đa dạng cho model, nên việc lọc đi làm kết quả kém hơn.

Hai lượt đáng chú ý nhất là `thu8` và `thu6`, đều dùng thêm tài nguyên tính toán (độ phân giải và số bước). Tôi chưa thử kết hợp `imgsz` 640 với 800 bước, nên chưa biết hai thay đổi có cộng dồn không.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.7 | 61.3 | 36.1 | 53.4 | 72.2 | 79.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.2 | 50.3 | 32.2 | 35.9 | 85.5 | 100.0 |
| thu8 | 30+200+230 | 400 | 640 | 10 | 69.5 | 77.2 | 61.7 | 68.7 | 76.3 | 99.8 |
| thu6 | 30+200+230 | 800 | 480 | 10 | 66.2 | 70.5 | 62.0 | 63.4 | 70.9 | 100.0 |
| thu4 | 30+200+230 | 400 | 480 | 10 | 62.7 | 71.9 | 53.4 | 62.6 | 68.9 | 100.0 |
| thu10 | 30+200+230 | 400 | 480 | 10 | 60.2 | 67.3 | 53.1 | 58.8 | 71.3 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.0 | 69.3 | 50.7 | 59.5 | 71.6 | 100.0 |
| thu7 | 30+200+230 | 400 | 480 | 10 | 59.8 | 69.8 | 49.7 | 61.8 | 66.9 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 59.7 | 66.9 | 52.5 | 57.3 | 74.3 | 100.0 |
| thu9 | 30+200+230 | 400 | 480 | 10 | 59.7 | 69.4 | 50.0 | 62.6 | 66.7 | 100.0 |
| thu5 | 30+400+0 | 400 | 480 | 10 | 59.0 | 67.9 | 50.1 | 54.2 | 68.9 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 56.6 | 65.5 | 47.8 | 58.8 | 70.6 | 100.0 |

Cấu hình đã chọn: **thu8** (30 ảnh thật, 200 ảnh synthetic, augmentation đơn giản cộng mosaic và dán xe, người, `imgsz` 640, 400 bước), AP50 thật 69.5, cao hơn `real_only` 20.8 điểm và cao hơn cấu hình gốc `thu4` 6.8 điểm. Mọi cấu hình có synthetic đều hơn `real_only` ít nhất 7.9 điểm. Ba yếu tố có ích là số lượng synthetic vừa phải (khoảng 200 ảnh), augmentation nâng cao và các thay đổi giúp model nhìn vật nhỏ tốt hơn, tức là tăng `imgsz` (`thu8`, +6.8) hoặc tăng số bước (`thu6`, +3.5). Chuyển màu `hist` (`thu7`), dán nhiều vật hơn (`thu9`) và lọc ảnh ban ngày (`thu10`) đều làm kết quả kém đi 2.5 đến 3.0 điểm.

Giới hạn của bằng chứng: tập so cấu hình chỉ có 24 ảnh và mỗi lượt chỉ huấn luyện một lần với seed 0, nên chênh khoảng 1 đến 3 điểm (như giữa `thu1`, `thu3`, `thu5` và `thu7`, `thu9`, `thu10`) có thể chỉ là nhiễu. Chênh của `thu8` (6.8 điểm) và `thu6` (3.5 điểm) so với `thu4` lớn hơn nhiễu đó nhưng chưa được kiểm lại với seed khác. Tôi đã so 12 cấu hình trên cùng 24 ảnh rồi chọn cấu hình cao nhất, nên 69.5 có thể cao hơn kết quả thật trên ảnh mới, và mức tăng 20.8 điểm cũng có thể bị ước lượng quá cao. Ngoài ra `thu4` đổi nhiều yếu tố cùng lúc nên chưa tách được tác động của từng kỹ thuật augmentation, và tôi chưa thử kết hợp `thu6` với `thu8`.
