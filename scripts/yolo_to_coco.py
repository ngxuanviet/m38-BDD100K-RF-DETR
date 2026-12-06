#!/usr/bin/env python3
"""Chuyển dataset YOLO (bdd100k_subset_9cls) sang COCO theo layout RF-DETR.

Layout đầu ra:
    <dst>/train/_annotations.coco.json  (+ ảnh, symlink hoặc copy)
    <dst>/valid/_annotations.coco.json  (chỉ ảnh trong val_natural.txt nếu có --val-list)
    <dst>/test/_annotations.coco.json

Chạy: python -I yolo_to_coco.py --src <bdd100k_subset_9cls> --dst <out> [--copy]
"""
import argparse, json, os, shutil
from pathlib import Path
from PIL import Image

SPLIT_OUT = {"train": "train", "val": "valid", "test": "test"}


def link_or_copy(src, dst, copy=False):
    """Symlink (nhanh, tiết kiệm đĩa); nếu không được (vd. Windows không có quyền) thì copy."""
    if copy:
        shutil.copy2(src, dst); return
    try:
        os.symlink(Path(src).resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def read_names(src: Path):
    names = {}
    for line in (src / "data.yaml").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if ":" in line and line.split(":")[0].isdigit():
            k, v = line.split(":", 1)
            names[int(k)] = v.strip()
    if not names:
        raise SystemExit("Không đọc được 'names' trong data.yaml")
    return [names[i] for i in sorted(names)]


def convert_split(src, dst, split, names, keep, copy, id_offset):
    img_dir, lab_dir = src / "images" / split, src / "labels" / split
    out = dst / SPLIT_OUT[split]
    out.mkdir(parents=True, exist_ok=True)
    images, anns, skipped = [], [], 0
    aid = 1
    for iid, img in enumerate(sorted(img_dir.glob("*.jpg")), start=1):
        if keep is not None and img.name not in keep:
            skipped += 1
            continue
        w, h = Image.open(img).size
        target = out / img.name
        if not target.exists():
            link_or_copy(img, target, copy)
        images.append({"id": iid, "file_name": img.name, "width": w, "height": h})
        lab = lab_dir / (img.stem + ".txt")
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            x0 = max(0.0, (cx - bw / 2) * w); y0 = max(0.0, (cy - bh / 2) * h)
            x1 = min(float(w), (cx + bw / 2) * w); y1 = min(float(h), (cy + bh / 2) * h)
            bw_px, bh_px = x1 - x0, y1 - y0
            if bw_px <= 1 or bh_px <= 1:
                continue
            anns.append({"id": aid, "image_id": iid, "category_id": c + id_offset,
                         "bbox": [round(x0, 2), round(y0, 2), round(bw_px, 2), round(bh_px, 2)],
                         "area": round(bw_px * bh_px, 2), "iscrowd": 0})
            aid += 1
    cats = [{"id": i + id_offset, "name": n} for i, n in enumerate(names)]
    (out / "_annotations.coco.json").write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats}))
    print(f"{split:>5} -> {SPLIT_OUT[split]:<5} ảnh={len(images):>6} box={len(anns):>7} bỏ qua={skipped}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--copy", action="store_true", help="copy ảnh thay vì symlink")
    ap.add_argument("--val-list", default="val_natural.txt",
                    help="file trong src liệt kê ảnh val tự nhiên; 'none' để dùng toàn bộ val")
    ap.add_argument("--id-offset", type=int, default=1, help="category_id = lớp YOLO + offset")
    a = ap.parse_args()
    names = read_names(a.src)
    print("Lớp:", names)
    keep = None
    if a.val_list.lower() != "none" and (a.src / a.val_list).exists():
        keep = {os.path.basename(l.strip()) for l in (a.src / a.val_list).read_text().splitlines() if l.strip()}
    for split in ("train", "val", "test"):
        convert_split(a.src, a.dst, split, names, keep if split == "val" else None, a.copy, a.id_offset)


if __name__ == "__main__":
    main()
