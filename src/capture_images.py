import argparse
import sys
import time
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, MAX_DISPLAY_WIDTH
from src.camera import IDSCamera


def main():
    parser = argparse.ArgumentParser(description="Capture raw images from camera.")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "raw_clean", help="Output folder")
    parser.add_argument("--prefix", type=str, default="img", help="Filename prefix")
    parser.add_argument("--cam", type=int, default=None, help="UVC camera index if needed")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cam = IDSCamera(preferred_uvc_index=args.cam)
    win = "Capture Images - [SPACE] Save | [Q] Quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    saved = 0
    print(f"Saving to {args.out} | Press [SPACE] to capture, [Q] to quit.")

    try:
        while True:
            frame = cam.read()
            if frame is None:
                continue

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Saved: {saved} ({args.out.name}) | [SPACE] Capture  [Q] Quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 230, 120),
                2,
            )

            scale = min(1.0, MAX_DISPLAY_WIDTH / preview.shape[1])
            disp = cv2.resize(preview, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                out_file = args.out / f"{args.prefix}_{int(time.time() * 1000)}.png"
                cv2.imwrite(str(out_file), frame)
                saved += 1
                print(f"[{saved}] Saved {out_file.name}")
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()