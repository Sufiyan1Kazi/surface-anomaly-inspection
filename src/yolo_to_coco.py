import argparse
import json
import random
import shutil
import sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR


def build_coco_split(pairs, img_out_dir, json_out_path):
    img_out_dir.mkdir(parents=True, exist_ok=True)
    json_out_path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    ann_id = 1

    for img_id, (img_path, lbl_path) in enumerate(pairs, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        shutil.copy2(img_path, img_out_dir / img_path.name)
        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w,
            "height": h,
        })

        # convert normalized yolo boxes to coco [x_min, y_min, width, height]
        for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, xc, yc, wn, hn = map(float, parts)
            bw = wn * w
            bh = hn * h
            x_min = (xc * w) - (bw / 2.0)
            y_min = (yc * h) - (bh / 2.0)

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    coco_data = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "object"}],
    }
    json_out_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Convert YOLO labels into COCO train/val split.")
    parser.add_argument("--src", type=Path, default=DATA_DIR / "yolox_labeled", help="Labeled YOLO folder")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "yolox_coco", help="Output COCO folder")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = args.src / "images"
    lbl_dir = args.src / "labels"
    exts = {".png", ".jpg", ".jpeg"}

    positives = []
    negatives = []

    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        if lbl_path.read_text(encoding="utf-8").strip() == "":
            negatives.append((img_path, lbl_path))
        else:
            positives.append((img_path, lbl_path))

    rng = random.Random(args.seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    pos_split = max(1, int(len(positives) * (1.0 - args.val_ratio)))
    neg_split = max(1, int(len(negatives) * (1.0 - args.val_ratio))) if negatives else 0

    train_pairs = positives[:pos_split] + negatives[:neg_split]
    val_pairs = positives[pos_split:] + negatives[neg_split:]

    build_coco_split(train_pairs, args.out / "train2017", args.out / "annotations" / "instances_train2017.json")
    build_coco_split(val_pairs, args.out / "val2017", args.out / "annotations" / "instances_val2017.json")

    print(f"Created COCO dataset -> Train: {len(train_pairs)} | Val: {len(val_pairs)}")


if __name__ == "__main__":
    main()