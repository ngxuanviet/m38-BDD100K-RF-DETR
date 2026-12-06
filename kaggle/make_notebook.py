#!/usr/bin/env python3
"""Sinh kaggle/rfdetr_bdd100k.ipynb (tự chứa: nhúng scripts/yolo_to_coco.py và scripts/eval_coco.py)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
conv = (ROOT / "scripts/yolo_to_coco.py").read_text()
evl = (ROOT / "scripts/eval_coco.py").read_text()

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(True)})

md("""
# RF-DETR-L trên BDD100K (bộ `bdd100k-hung-distill`, 9 lớp)
Thêm dataset `ngxuanviet/bdd100k-hung-distill` vào notebook, bật **GPU (T4 x2 hoặc P100)** và **Internet**.
Mỗi lần chạy = một thí nghiệm. Sửa ô tham số, chạy lần lượt các ô. Đừng chạy quá 9 giờ/phiên.
""")

code('''
# ===== THAM SỐ THÍ NGHIỆM =====
RES = 704            # bội số của 32 (patch 16 x 2 cửa sổ). Thử 704 -> 896 -> 1024
N_TRAIN = 5000       # số ảnh train (tối đa 10000)
EPOCHS = 15
BATCH, ACCUM = 4, 4  # batch hiệu dụng = BATCH*ACCUM (nếu OOM: BATCH=2, ACCUM=8 hoặc GRAD_CKPT=True)
GRAD_CKPT = False
SEED = 0
EXP = f"rfdetrL_r{RES}_n{N_TRAIN}_e{EPOCHS}"
''')

code('''
import subprocess, sys
print(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout)
!pip install -q "rfdetr[train]==1.13.0" pycocotools pandas
import torch; print(torch.__version__, torch.cuda.is_available())
''')

code("%%writefile /kaggle/working/yolo_to_coco.py\n" + conv)
code("%%writefile /kaggle/working/eval_coco.py\n" + evl)

code('''
import glob, os, subprocess
hits = glob.glob("/kaggle/input/**/bdd100k_subset_9cls", recursive=True)
assert hits, "Không thấy bdd100k_subset_9cls: đã thêm dataset vào notebook chưa?"
SRC = hits[0]; COCO = "/kaggle/working/coco"; print(SRC)
r = subprocess.run(["python", "-I", "/kaggle/working/yolo_to_coco.py", "--src", SRC, "--dst", COCO],
                   capture_output=True, text=True); print(r.stdout, r.stderr[-2000:])
''')

code('''
# Tập con train cố định (seed) + valid/test dùng chung qua symlink
import json, random
DS = f"/kaggle/working/ds_{N_TRAIN}"
os.makedirs(f"{DS}/train", exist_ok=True)
tr = json.load(open(f"{COCO}/train/_annotations.coco.json"))
rng = random.Random(SEED); ids = sorted(i["id"] for i in tr["images"]); rng.shuffle(ids); keep = set(ids[:N_TRAIN])
imgs = [i for i in tr["images"] if i["id"] in keep]
anns = [a for a in tr["annotations"] if a["image_id"] in keep]
for i in imgs:
    d = f"{DS}/train/{i['file_name']}"
    if not os.path.exists(d): os.symlink(os.path.realpath(f"{COCO}/train/{i['file_name']}"), d)
json.dump({"images": imgs, "annotations": anns, "categories": tr["categories"]}, open(f"{DS}/train/_annotations.coco.json", "w"))
for s in ("valid", "test"):
    if not os.path.exists(f"{DS}/{s}"): os.symlink(f"{COCO}/{s}", f"{DS}/{s}")
import collections
names = {c["id"]: c["name"] for c in tr["categories"]}
print(len(imgs), "ảnh", len(anns), "box")
print({names[k]: v for k, v in sorted(collections.Counter(a["category_id"] for a in anns).items())})
''')

code('''
# Kiểm tra trực quan: vẽ 6 ảnh train kèm box
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
by = collections.defaultdict(list)
for a in anns: by[a["image_id"]].append(a)
fig, ax = plt.subplots(2, 3, figsize=(18, 7))
for axx, im in zip(ax.ravel(), rng.sample(imgs, 6)):
    pic = Image.open(f"{DS}/train/{im['file_name']}").convert("RGB"); dr = ImageDraw.Draw(pic)
    for a in by[im["id"]]:
        x, y, w, h = a["bbox"]; dr.rectangle([x, y, x + w, y + h], outline="red", width=3); dr.text((x, y), names[a["category_id"]], fill="yellow")
    axx.imshow(pic); axx.axis("off")
plt.tight_layout(); plt.show()
''')

code('''
# Đo thời gian: chạy 1 epoch thử khi cần. Huấn luyện:
from rfdetr import RFDETRLarge
OUT = f"/kaggle/working/{EXP}"
model = RFDETRLarge(resolution=RES, gradient_checkpointing=GRAD_CKPT)
model.train(dataset_dir=DS, epochs=EPOCHS, batch_size=BATCH, grad_accum_steps=ACCUM, lr=1e-4,
            output_dir=OUT, checkpoint_interval=5, early_stopping=True, early_stopping_patience=5,
            log_per_class_metrics=True, seed=SEED)
''')

code('''
# Kiểm tra số lớp/tên lớp mà model đã học + liệt kê checkpoint
print(open(f"{OUT}/training_config.json").read()[:1500])
print(sorted(os.listdir(OUT)))
''')

code('''
# Dự đoán trên valid (2000 ảnh tự nhiên) -> COCO json -> chấm
import json, glob
best = f"{OUT}/checkpoint_best_total.pth"
m = RFDETRLarge(pretrain_weights=best, resolution=RES, num_classes=9)
print("class_names:", m.class_names)
gt = json.load(open(f"{COCO}/valid/_annotations.coco.json"))
cat_by_name = {c["name"]: c["id"] for c in gt["categories"]}
preds = []
files = {i["file_name"]: i["id"] for i in gt["images"]}
names_sorted = sorted(files)
for k in range(0, len(names_sorted), 8):
    batch = names_sorted[k:k + 8]
    dets = m.predict([f"{COCO}/valid/{f}" for f in batch], threshold=0.001)
    dets = dets if isinstance(dets, list) else [dets]
    for f, d in zip(batch, dets):
        for (x0, y0, x1, y1), s, c in zip(d.xyxy, d.confidence, d.class_id):
            if int(c) >= len(m.class_names):   # ô 'không có vật thể' xuất hiện khi ngưỡng rất thấp
                continue
            preds.append({"image_id": files[f], "category_id": cat_by_name[m.class_names[int(c)]],
                          "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
json.dump(preds, open(f"{OUT}/preds_valid.json", "w")); print(len(preds), "dự đoán")
''')

code('''
r = subprocess.run(["python", "-I", "/kaggle/working/eval_coco.py", "--gt", f"{COCO}/valid/_annotations.coco.json",
    "--pred", f"{OUT}/preds_valid.json", "--manifest", f"{SRC}/manifest.csv", "--out", f"{OUT}/eval_valid.json"],
    capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-1500:])
''')

code('''
# Gói kết quả nhỏ để tải về (không kèm file .ckpt lớn)
import shutil
keep = [f"{OUT}/{f}" for f in ("training_config.json", "eval_valid.json", "checkpoint_best_total.pth") if os.path.exists(f"{OUT}/{f}")]
os.makedirs("/kaggle/working/results", exist_ok=True)
for f in keep: shutil.copy(f, "/kaggle/working/results/")
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.png") + glob.glob(f"{OUT}/*.json"): shutil.copy(f, "/kaggle/working/results/")
print(os.listdir("/kaggle/working/results"))
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle/rfdetr_bdd100k.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(cells), "cells")
