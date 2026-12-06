# Chạy thí nghiệm trên máy local

Cần **GPU NVIDIA** (CUDA). Bản L trên CPU không thực tế (chỉ dùng `--allow-cpu` để thử đường ống). Mọi bước chạy bằng một lệnh: `scripts/run_experiment.py` (chuyển nhãn → train → dự đoán → chấm theo lớp/điều kiện).

## 1. Cài đặt
```bash
git clone git@github.com:ngxuanviet/m38-BDD100K-RF-DETR.git && cd m38-BDD100K-RF-DETR
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# PyTorch bản CUDA: chọn đúng lệnh ở https://pytorch.org/get-started/locally/ (ví dụ cu124)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "rfdetr[train]==1.13.0" pycocotools pandas pillow kaggle
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Windows: tạo symlink có thể cần quyền; script tự chuyển sang copy ảnh (tốn thêm ~0,7 GB). Đặt `num_workers` thấp (`--workers 0`) nếu dataloader lỗi trên Windows.

## 2. Tải dataset (cần `~/.kaggle/kaggle.json`)
```bash
kaggle datasets download ngxuanviet/bdd100k-hung-distill -p data --unzip
# kết quả: data/bdd100k_subset_9cls/{images,labels,manifest.csv,val_natural.txt,...}
```

## 3. Chạy theo cổng
```bash
# Cổng 1: thử nhanh, đo giờ/epoch và VRAM
python scripts/run_experiment.py --src data/bdd100k_subset_9cls --work runs --model large --n-train 500 --epochs 2
# Cổng 2: 5.000 ảnh, 704 px
python scripts/run_experiment.py --src data/bdd100k_subset_9cls --work runs --model large --res 704 --n-train 5000 --epochs 15
# Cổng 3: quét độ phân giải (bội số của 32), 10.000 ảnh
python scripts/run_experiment.py --src data/bdd100k_subset_9cls --work runs --model large --res 1024 --n-train 10000 --epochs 15 --batch 2 --accum 8
```
Kết quả: `runs/<tên>/eval_valid.json` (mAP, AP small, AR, recall@0,5 theo lớp, lát cắt ngày/đêm/thời tiết/cảnh), `checkpoint_best_total.pth`, `metrics.csv`. Chạy lại bước chấm: thêm `--skip-train`. Train tiếp: `--resume runs/<tên>/last.ckpt`.

## 4. Cấu hình theo VRAM (batch hiệu dụng = batch × accum)
| VRAM | Gợi ý cho `--model large --res 704` | Trạng thái |
|---|---|---|
| 16 GB | `--batch 4 --accum 4` | **Đã chạy được** (Kaggle T4 16 GB, 2 epoch) |
| 24 GB | `--batch 8 --accum 2` | Theo bảng minh họa trong tài liệu RF-DETR, chưa thử |
| 8–12 GB | `--batch 1 --accum 16 --grad-ckpt` (có thể giảm `--res 576`) | Chưa thử |
| Hết VRAM ở độ phân giải cao | giảm `--batch`, tăng `--accum`, thêm `--grad-ckpt` | – |

Số đo tham khảo từ Kaggle (2×T4): ≈1,8 phút/epoch cho 500 ảnh train (gồm validation 2.000 ảnh). Một GPU và tập 5.000 ảnh sẽ chậm hơn nhiều; hãy đo ở cổng 1.

## 5. Lưu ý
- mAP tổng và ngưỡng tính trên `valid` (2.000 ảnh tự nhiên). Không dùng `test` (nhãn chưa duyệt tay).
- Đã chạy thử luồng này trên CPU với `RFDETRNano` (24 ảnh, 1 epoch) để kiểm tra đường ống; chưa chạy bản L trên GPU local.
- Ảnh/nhãn BDD100K không đưa vào git (giấy phép giáo dục/nghiên cứu).
