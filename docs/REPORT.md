# Báo cáo: phát hiện bounding box trên BDD100K (ưu tiên độ chính xác)

Ngày: 2026-12-06. Trạng thái: **đã chuẩn bị xong pipeline và kiểm tra phần dữ liệu/chấm điểm; chưa train trên GPU**.

## 1. Kết luận ngắn
- Kế hoạch ban đầu (pretrained → thử trên tập nhỏ → train full trên GPU thuê → export ONNX/OpenVINO) **khả thi**, nhưng cần sửa vài chỗ (mục 2).
- Thử **RF-DETR-L** trước là hợp lý: Apache 2.0, COCO AP 56,5 (theo Roboflow), fine-tune bằng API đơn giản, export ONNX/OpenVINO/TensorRT.
- **Kaggle free đủ cho các cổng thử nghiệm** (5k–10k ảnh, 704–1024 px), **không đủ** để train full 70k ảnh ở độ phân giải cao. Lần train chốt nên thuê GPU.
- Chưa có số đo BDD100K nào cho RF-DETR-L. Mọi nhận định "tốt hơn" còn phải chứng minh bằng thí nghiệm trong repo này.

## 2. Những điểm đã chỉnh so với kế hoạch ban đầu
| Điểm | Vấn đề | Cách xử lý |
|---|---|---|
| "RT-DETR là số một vì không NMS" | Chưa có bằng chứng trên BDD100K. Một luận văn ADAS và một bài báo cho thấy YOLOv8/RT-DETR chênh nhau chỉ vài điểm, YOLO thường nhỉnh hơn | Thi các ứng viên cùng điều kiện rồi mới chọn |
| `RT-DETRv2-L` | Không nằm trong Ultralytics, khác pipeline | Dùng RF-DETR (thư viện `rfdetr`) |
| Cân bằng lớp `train` | Lớp này chỉ có vài trăm box, không cân bằng được | Bộ dataset đã bỏ lớp `train` (9 lớp) |
| `imgsz=1280` | Ảnh gốc 1280×720. RF-DETR train với **độ phân giải vuông**, bội số của 32 | Quét 704 / 896 / 1024 / (1280) trên cùng tập |
| `.engine` TensorRT | Gắn với GPU và phiên bản | Build trên máy đích |
| Distillation | Không có sẵn ổn định cho các model này | Bỏ khỏi giai đoạn đầu |
| Recall | Các model card tham khảo không công bố recall | `eval_coco.py` tính AR và recall theo lớp |

## 3. Ứng viên (tính đến 2026-12)
| Model | COCO AP bản L | Giấy phép | Ưu tiên |
|---|---|---|---|
| RF-DETR-L | 56,5 (Roboflow) | Apache 2.0 (XL/2XL: PML 1.0) | **Thử trước** |
| YOLO26-L | chưa lấy được | AGPL-3.0 | Baseline đối chứng |
| D-FINE-L (Objects365) | ≈57,3 (trí nhớ, chưa kiểm) | Apache 2.0 (trí nhớ) | Nếu còn ngân sách |
| DEIMv2-L | 56,0 (khảo sát) | cần kiểm tra (DINOv3) | Tùy chọn |
| RT-DETRv4-L | 55,4 (arXiv) | cần kiểm tra | Tùy chọn |

Số COCO lấy từ nhiều nguồn khác nhau, không so từng điểm với nhau và **không dự đoán được mAP trên BDD100K**.

## 4. Tham chiếu BDD100K (bộ mirror trên Hugging Face)
Collection `dronefreak/bdd100k-object-detection-community-mirrors` (bản sao baseline 2020 của Berkeley/SysCV, ~80 model; mới đọc 4 card):

| Model | mAP50-95 | mAP50 | AP small |
|---|---|---|---|
| ATSS R50 (1280×720) | 31,5 | 55,7 | 13,7 |
| Faster R-CNN R50 (detectron2) | 30,9 | 57,2 | 14,7 |
| Faster R-CNN R50 (mmdet) | 29,3 | 54,4 | 13,2 |
| YOLOv3 (608) | 24,6 | 49,8 | 8,6 |

Hạn chế: 10 lớp (có `train` ≈ 0 AP), cấu hình huấn luyện khác nhau, card detectron2 có mâu thuẫn thứ tự lớp, không công bố precision/recall. Chỉ dùng làm **mốc cỡ độ lớn**, không so trực tiếp với bộ 9 lớp ở đây (quy đổi thô: bỏ lớp AP 0 làm số 9 lớp cao hơn ≈10%).

## 5. Dataset dùng: `ngxuanviet/bdd100k-hung-distill`
Đã tải và kiểm tra (YOLO, 9 lớp: car, truck, bus, person, rider, bike, motor, traffic light, traffic sign; ảnh gốc **1280×720**, đã xác nhận trên 400 ảnh).

| Tập | Ảnh | Box (sau chuyển) | Ghi chú |
|---|---|---|---|
| train | 10.000 | 218.574 | Chọn cân bằng lớp hiếm/điều kiện, **không** đại diện phân phối thật |
| valid (val_natural.txt) | 2.000 | 36.501 | Phần "tự nhiên" của val → dùng chấm mAP tổng và ngưỡng |
| (31 ảnh val thêm) | 31 | – | Chỉ để đủ lớp hiếm, bị loại khỏi `valid` |
| test | 250 | 5.368 | Nhãn **chưa duyệt tay**; khoảng tin cậy ±11–13 điểm với bus/rider/bike/motor |

Số box lớp hiếm trong `valid`: motor 88, rider 136, bike 219 (category_id 7, 5, 6 trong COCO của script) → AP các lớp này nhiễu. `val_rest` (6.070 ảnh) **không** có trong bản upload.
Train sau chuyển ít hơn data card 20 box (box ≤1 px bị loại). Nguồn BDD100K có giấy phép giáo dục/nghiên cứu/phi lợi nhuận.

## 6. Đã làm và đã kiểm tra
| Hạng mục | Trạng thái |
|---|---|
| `scripts/yolo_to_coco.py` | Chạy trên dữ liệu thật; số ảnh/box khớp data card (test đúng 5.368) |
| `scripts/eval_coco.py` | Dùng nhãn thật làm dự đoán → mAP50-95 = 1,0, AR = 1,0 mọi lớp; có lát cắt ngày/đêm, thời tiết, cảnh từ `manifest.csv` |
| Luồng RF-DETR end-to-end (CPU, `RFDETRNano`, 24 ảnh train, 1 epoch, 384 px) | **Chạy được**: tải pretrained, đọc dataset COCO do script sinh ra, tự nhận **9 lớp** và tên lớp (`training_config.json`), sinh `checkpoint_best_total.pth`, `predict` → COCO json → `eval_coco.py` chạy hết. Số mAP của lần thử này vô nghĩa (≈0,007) vì chỉ là kiểm tra đường ống |
| `kaggle/rfdetr_bdd100k.ipynb` | Kiểm tra cú pháp, tên tham số đối chiếu mã nguồn rfdetr 1.13.0, và các ô dữ liệu/dự đoán/chấm đã được thử bằng smoke test trên. **Chưa chạy trên GPU/Kaggle với bản L** |

Chưa có số liệu huấn luyện nào. Chưa xác nhận: cách RF-DETR đưa ảnh 16:9 về hình vuông (nhiều khả năng kéo giãn), VRAM thực tế của bản L ở 704/1024/1280, thời gian mỗi epoch trên T4/P100.

## 7. Kế hoạch thí nghiệm
1. **Cổng 1 – chạy thử:** `N_TRAIN=500`, 1–2 epoch ở 704 → lấy thời gian/epoch và VRAM, xem `training_config.json` đúng 9 lớp.
2. **Cổng 2 – train ngắn:** `N_TRAIN=5000`, 15 epoch, 704 → so mAP, AP small, recall theo lớp với mốc 31,5 (chỉ tham khảo).
3. **Cổng 3 – quét độ phân giải:** 704 vs 896/1024 trên 10.000 ảnh (có thể chạy 2 GPU T4 song song).
4. **Đối chứng:** YOLO26-L trên cùng tập/script chấm. RF-DETR-L chỉ đáng giữ nếu hơn khoảng 2 điểm mAP50-95 (ngưỡng đề xuất, cần đo nhiễu bằng 2 seed) hoặc recall tốt hơn rõ trên pedestrian/rider/xe hai bánh.
5. **Train chốt:** thuê GPU, dùng cấu hình thắng; sau đó export ONNX/OpenVINO và đo lại mAP, recall, tốc độ trên laptop đích.

Chỉ số báo cáo: mAP50-95, mAP50, AP small, AR, recall@IoU0,5 theo lớp, lát cắt ngày/đêm/mưa/tuyết. mAP tổng và ngưỡng confidence tính trên `valid`, không dùng test (nhãn chưa duyệt).

## 8. Rủi ro và việc chưa rõ
- Vật thể nhỏ (đèn, biển báo): RF-DETR ở 704 có thể yếu; tài liệu không có hướng dẫn riêng.
- Input chữ nhật: tài liệu chỉ nói `resolution` là số nguyên; API `predict(shape=(h,w))` có nhưng model train ở dạng vuông – cần đo trước khi dùng.
- Hạn mức Kaggle: các nguồn mâu thuẫn (≈30 giờ GPU/tuần; phiên 9 hay 12 giờ); kiểm tra trong trang Settings của tài khoản.
- Cấu hình laptop đích chưa biết → chưa ước lượng được tốc độ inference.
- Giấy phép: Ultralytics là AGPL-3.0; BDD100K hạn chế thương mại; chia sẻ công khai dataset dẫn xuất cần cân nhắc.

## 9. Nguồn
- RF-DETR: https://github.com/roboflow/rf-detr, https://rfdetr.roboflow.com/latest/, https://arxiv.org/html/2511.09554
- RT-DETRv4: https://arxiv.org/abs/2510.25257 · YOLO26: https://arxiv.org/pdf/2601.12882
- Khảo sát 2026: https://www.preprints.org/manuscript/202611.2992
- BDD100K mirror: https://huggingface.co/collections/dronefreak/bdd100k-object-detection-community-mirrors
- Kaggle GPU (không chính thức, mâu thuẫn): https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/
- Đã đọc mã nguồn `rfdetr` 1.13.0 (PyPI) để đối chiếu tên tham số.
