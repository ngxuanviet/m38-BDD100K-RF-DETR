#!/usr/bin/env python3
"""Chạy trọn một thí nghiệm RF-DETR trên máy local: chuyển nhãn -> train -> dự đoán -> chấm.

Ví dụ (GPU 24 GB):
  python scripts/run_experiment.py --src data/bdd100k_subset_9cls --work runs --model large --res 704 --n-train 5000 --epochs 15
Ví dụ (GPU 8 GB):
  python scripts/run_experiment.py --src ... --work runs --model large --res 704 --n-train 5000 --epochs 15 --batch 1 --accum 16 --grad-ckpt
Chạy lại bước chấm với checkpoint có sẵn: thêm --skip-train.
"""
import argparse, collections, json, os, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from yolo_to_coco import link_or_copy  # noqa: E402

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def convert(src: Path, coco: Path):
    if (coco / "train/_annotations.coco.json").exists():
        print("[convert] đã có", coco); return
    subprocess.run([sys.executable, "-I", str(HERE / "yolo_to_coco.py"), "--src", str(src), "--dst", str(coco)], check=True)


def make_subset(coco: Path, ds: Path, n: int, seed: int):
    (ds / "train").mkdir(parents=True, exist_ok=True)
    tr = json.load(open(coco / "train/_annotations.coco.json"))
    ids = sorted(i["id"] for i in tr["images"]); random.Random(seed).shuffle(ids); keep = set(ids[:n])
    imgs = [i for i in tr["images"] if i["id"] in keep]
    anns = [a for a in tr["annotations"] if a["image_id"] in keep]
    for i in imgs:
        d = ds / "train" / i["file_name"]
        if not d.exists(): link_or_copy(coco / "train" / i["file_name"], d)
    json.dump({"images": imgs, "annotations": anns, "categories": tr["categories"]}, open(ds / "train/_annotations.coco.json", "w"))
    for s in ("valid", "test"):
        t = ds / s
        if not t.exists():
            try: os.symlink((coco / s).resolve(), t, target_is_directory=True)
            except OSError:
                import shutil; shutil.copytree(coco / s, t, copy_function=lambda a, b: link_or_copy(a, b))
    names = {c["id"]: c["name"] for c in tr["categories"]}
    print(f"[subset] {len(imgs)} ảnh, {len(anns)} box:", {names[k]: v for k, v in sorted(collections.Counter(a['category_id'] for a in anns).items())})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="thư mục bdd100k_subset_9cls")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--model", default="large", choices=MODELS)
    ap.add_argument("--res", type=int, default=None, help="bội số của 32 (patch*cửa sổ); bỏ trống = mặc định của model (large: 704)")
    ap.add_argument("--n-train", type=int, default=5000); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", default="4", help="số nguyên hoặc 'auto'"); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--resume", default=None)
    ap.add_argument("--skip-train", action="store_true"); ap.add_argument("--max-eval", type=int, default=None, help="chỉ chấm N ảnh valid đầu tiên (thử nhanh)")
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--name", default=None)
    a = ap.parse_args()

    import torch
    if not torch.cuda.is_available() and not a.allow_cpu:
        sys.exit("Không thấy GPU CUDA. Train bản này trên CPU không thực tế. Thêm --allow-cpu chỉ để thử đường ống.")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); print(f"[gpu] {p.name} {p.total_memory / 2**30:.1f} GB x{torch.cuda.device_count()}")
    from rfdetr import __dict__ as rf
    cls = rf[MODELS[a.model]]
    kw = {} if a.res is None else {"resolution": a.res}
    if a.grad_ckpt: kw["gradient_checkpointing"] = True
    exp = a.name or f"{a.model}_r{a.res or 'def'}_n{a.n_train}_e{a.epochs}"
    out = a.work / exp; coco = a.work / "coco"; ds = a.work / f"ds_{a.n_train}"
    a.work.mkdir(parents=True, exist_ok=True)

    convert(a.src, coco); make_subset(coco, ds, a.n_train, a.seed)

    if not a.skip_train:
        t0 = time.time()
        model = cls(**kw)
        targs = dict(dataset_dir=str(ds), epochs=a.epochs, batch_size=a.batch if a.batch == "auto" else int(a.batch),
                     grad_accum_steps=a.accum, lr=a.lr, output_dir=str(out), checkpoint_interval=5, early_stopping=True,
                     early_stopping_patience=a.patience, log_per_class_metrics=True, seed=a.seed, num_workers=a.workers)
        if a.resume: targs["resume"] = a.resume
        if not torch.cuda.is_available(): targs["device"] = "cpu"
        model.train(**targs)
        print(f"[train] xong sau {(time.time() - t0) / 60:.1f} phút")

    # ---- dự đoán + chấm trên valid (2000 ảnh tự nhiên) ----
    best = out / "checkpoint_best_total.pth"
    m = cls(pretrain_weights=str(best), num_classes=9, **kw)
    gt = json.load(open(coco / "valid/_annotations.coco.json"))
    cat = {c["name"]: c["id"] for c in gt["categories"]}
    files = {i["file_name"]: i["id"] for i in gt["images"]}
    names = sorted(files)[: a.max_eval]
    gt_small = gt if a.max_eval is None else {**gt, "images": [i for i in gt["images"] if i["file_name"] in set(names)]}
    if a.max_eval is not None:
        keep = {i["id"] for i in gt_small["images"]}
        gt_small = {**gt_small, "annotations": [x for x in gt["annotations"] if x["image_id"] in keep]}
    gt_path = out / "gt_valid_eval.json"; json.dump(gt_small, open(gt_path, "w"))
    preds, t0 = [], time.time()
    for k in range(0, len(names), 8):
        b = names[k:k + 8]
        dets = m.predict([str(coco / "valid" / f) for f in b], threshold=0.001)
        dets = dets if isinstance(dets, list) else [dets]
        for f, d in zip(b, dets):
            for (x0, y0, x1, y1), s, c in zip(d.xyxy, d.confidence, d.class_id):
                if int(c) >= len(m.class_names): continue   # ô 'không có vật thể'
                preds.append({"image_id": files[f], "category_id": cat[m.class_names[int(c)]],
                              "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    print(f"[predict] {len(names)} ảnh, {len(preds)} box, {(time.time() - t0) / max(len(names), 1):.2f} s/ảnh")
    pp = out / "preds_valid.json"; json.dump(preds, open(pp, "w"))
    subprocess.run([sys.executable, "-I", str(HERE / "eval_coco.py"), "--gt", str(gt_path), "--pred", str(pp),
                    "--manifest", str(a.src / "manifest.csv"), "--out", str(out / "eval_valid.json")], check=True)
    print("[xong] kết quả:", out / "eval_valid.json")


if __name__ == "__main__":
    main()
