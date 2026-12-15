import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="Create empty YOLO label files for background-only images.")
    parser.add_argument("--source", type=Path, default=DATA_DIR / "raw_yolox", help="Raw image folder")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "yolox_labeled", help="Labeled dataset folder")
    parser.add_argument("--prefix", type=str, default="True_negative_", help="Filename prefix for negative frames")
    args = parser.parse_args()

    img_dir = args.out / "images"
    lbl_dir = args.out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg"}
    found = {}

    for folder in (args.source, img_dir):
        if folder.exists():
            for p in folder.glob(f"{args.prefix}*"):
                if p.suffix.lower() in exts:
                    found[p.name] = p

    if not found:
        print(f"No '{args.prefix}*' images found.")
        return

    for name, src_path in sorted(found.items()):
        dst_img = img_dir / name
        if src_path.resolve() != dst_img.resolve():
            shutil.copy2(src_path, dst_img)
        (lbl_dir / f"{src_path.stem}.txt").write_text("", encoding="utf-8")

    print(f"Created {len(found)} empty label files in {lbl_dir}")


if __name__ == "__main__":
    main()