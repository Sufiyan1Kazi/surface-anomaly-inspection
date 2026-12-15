import argparse
import shutil
import sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ALIGN_PAD_RATIO, DATA_DIR
from src.align_crop import detect_and_align_mold


def corners_to_yolo(pts, img_w, img_h, pad=ALIGN_PAD_RATIO):
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    bw, bh = x2 - x1, y2 - y1

    x1 = max(0.0, x1 - pad * bw)
    y1 = max(0.0, y1 - pad * bh)
    x2 = min(float(img_w), x2 + pad * bw)
    y2 = min(float(img_h), y2 + pad * bh)

    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    wn = (x2 - x1) / img_w
    hn = (y2 - y1) / img_h

    box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    return xc, yc, wn, hn, box


def main():
    parser = argparse.ArgumentParser(description="Auto-generate YOLO labels from object boundary.")
    parser.add_argument("--source", type=Path, default=DATA_DIR / "raw_yolox", help="Raw YOLOX images")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "yolox_labeled", help="Output labeled folder")
    args = parser.parse_args()

    img_dir = args.out / "images"
    lbl_dir = args.out / "labels"
    prev_dir = args.out / "preview"

    for d in (img_dir, lbl_dir, prev_dir):
        d.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg"}
    labeled = 0
    skipped = []

    for img_path in sorted(p for p in args.source.iterdir() if p.suffix.lower() in exts):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        h, w = frame.shape[:2]
        _, _, pts = detect_and_align_mold(frame)
        if pts is None:
            skipped.append(img_path.name)
            continue

        shutil.copy2(img_path, img_dir / img_path.name)

        xc, yc, wn, hn, (x1, y1, x2, y2) = corners_to_yolo(pts, w, h)
        (lbl_dir / f"{img_path.stem}.txt").write_text(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n", encoding="utf-8")

        vis = frame.copy()
        cv2.polylines(vis, [pts.astype("int32")], isClosed=True, color=(0, 255, 0), thickness=3)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color=(255, 120, 0), thickness=3)
        cv2.imwrite(str(prev_dir / f"{img_path.stem}.jpg"), vis)
        labeled += 1

    print(f"Labeled {labeled} images -> {args.out}")
    if skipped:
        print(f"Skipped ({len(skipped)}): {skipped}")


if __name__ == "__main__":
    main()