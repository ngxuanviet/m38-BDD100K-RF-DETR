# bbox-bdd100k

Phát hiện vật thể (bounding box) trên BDD100K, ưu tiên độ chính xác. Thử nghiệm **RF-DETR-L** fine-tune trên Kaggle (GPU free), các bước nặng thuê GPU sau.

- Báo cáo đầy đủ: [`docs/REPORT.md`](docs/REPORT.md)
- Dataset: Kaggle `ngxuanviet/bdd100k-hung-distill` (YOLO, 9 lớp; **không** nằm trong repo)

## Cấu trúc
| Đường dẫn | Nội dung |
|---|---|
| `scripts/yolo_to_coco.py` | Chuyển YOLO → COCO (layout RF-DETR: `train/ valid/ test/`) |
| `scripts/run_experiment.py` | Chạy trọn một thí nghiệm RF-DETR local (chuyển nhãn → train → dự đoán → chấm) |
| `scripts/eval_coco.py` | Chấm AP/AR tổng, theo lớp, theo ngày/đêm, thời tiết, cảnh |
| `kaggle/make_notebook.py` | Sinh `kaggle/rfdetr_bdd100k.ipynb` (nhúng 2 script trên) |
| `kaggle/rfdetr_bdd100k.ipynb` | Notebook thí nghiệm chạy trên Kaggle |
| `docs/REPORT.md` | Tư vấn, so sánh model, kế hoạch, kết quả kiểm tra |

## Chạy nhanh trên Kaggle
1. Tạo notebook, thêm dataset `ngxuanviet/bdd100k-hung-distill`, bật GPU và Internet.
2. Import `kaggle/rfdetr_bdd100k.ipynb`, sửa ô tham số (`RES`, `N_TRAIN`, `EPOCHS`), chạy lần lượt.
3. Kết quả (chỉ số theo lớp/điều kiện) ở `/kaggle/working/results/`.

## Chạy trên máy local (GPU NVIDIA)
Xem [`docs/LOCAL.md`](docs/LOCAL.md): cài đặt, tải dataset và lệnh `scripts/run_experiment.py` cho từng cổng thí nghiệm.

## Chuyển nhãn cục bộ
```bash
python -I scripts/yolo_to_coco.py --src <bdd100k_subset_9cls> --dst <out_dir>
python -I scripts/eval_coco.py --gt <out_dir>/valid/_annotations.coco.json --pred preds.json --manifest <bdd100k_subset_9cls>/manifest.csv
```
Cần `pillow`, `pycocotools`, `pandas`.

## Giấy phép dữ liệu
BDD100K chỉ dùng cho giáo dục/nghiên cứu/phi lợi nhuận. Không đưa ảnh hay nhãn vào repo này.
