#!/usr/bin/env python3
"""Chấm COCO (AP/AR) tổng, theo lớp và theo điều kiện (ngày/đêm, thời tiết, cảnh).

    python -I eval_coco.py --gt valid/_annotations.coco.json --pred preds.json \
        --manifest bdd100k_subset_9cls/manifest.csv --out report.json

preds.json: list COCO {image_id, category_id, bbox[x,y,w,h], score}.
"""
import argparse, contextlib, io, json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _ap(e, area=0, iou=None):
    p = e.eval["precision"]  # T,R,K,A,M (M cuối = maxDets lớn nhất)
    p = p[:, :, :, area, -1] if iou is None else p[iou:iou + 1, :, :, area, -1]
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def _ar(e, area=0):
    r = e.eval["recall"][:, :, area, -1]  # T,K
    r = r[r > -1]
    return float(r.mean()) if r.size else float("nan")


def run(gt, preds, img_ids, cat_ids=None, max_dets=(1, 10, 500)):
    """AP/AR với tối đa max_dets[-1] box/ảnh (mặc định 500, không cắt ở 100 như COCO chuẩn)."""
    ids = set(img_ids)
    sel = [p for p in preds if p["image_id"] in ids] or [
        {"image_id": img_ids[0], "category_id": gt.getCatIds()[0], "bbox": [0, 0, 1, 1], "score": 0.0}]
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(sel)
        e = COCOeval(gt, dt, "bbox")
        e.params.imgIds = list(img_ids)
        e.params.maxDets = list(max_dets)
        if cat_ids is not None:
            e.params.catIds = list(cat_ids)
        e.evaluate(); e.accumulate()
    return {"mAP50-95": _ap(e), "mAP50": _ap(e, iou=0), "AP_small": _ap(e, 1), "AP_medium": _ap(e, 2),
            "AP_large": _ap(e, 3), "AR": _ar(e), "AR_small": _ar(e, 1)}, e


def per_class_ap(e, gt):
    p = e.eval["precision"]  # T,R,K,A,M
    out = {}
    for k, cid in enumerate(e.params.catIds):
        x = p[:, :, k, 0, -1]; x = x[x > -1]
        out[gt.cats[cid]["name"]] = float(x.mean()) if x.size else float("nan")
    return out


def per_class_recall(e, gt, iou_idx=0):
    r = e.eval["recall"]  # T,K,A,M ; iou_idx 0 -> IoU 0.5
    return {gt.cats[cid]["name"]: float(r[iou_idx, k, 0, -1]) for k, cid in enumerate(e.params.catIds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--manifest"); ap.add_argument("--out")
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.gt)
    preds = json.load(open(a.pred))
    ids = sorted(gt.getImgIds())
    res = {}
    res["ALL"], e = run(gt, preds, ids)
    res["per_class_AP50-95"] = per_class_ap(e, gt)
    res["per_class_recall@IoU0.5"] = per_class_recall(e, gt)
    if a.manifest:
        import pandas as pd
        m = pd.read_csv(a.manifest).set_index("name")
        name2id = {gt.imgs[i]["file_name"]: i for i in ids}
        res["slices"] = {}
        for col in ("timeofday", "weather", "scene"):
            for val, grp in m.loc[[n for n in name2id if n in m.index]].groupby(col):
                sel = [name2id[n] for n in grp.index]
                if len(sel) >= 30:
                    r, _ = run(gt, preds, sel)
                    r["n_img"] = len(sel)
                    res["slices"][f"{col}={val}"] = r
    txt = json.dumps(res, indent=2, ensure_ascii=False, default=lambda x: None if np.isnan(x) else x)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
