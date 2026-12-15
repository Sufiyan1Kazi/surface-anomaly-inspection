import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ALIGN_PAD_RATIO, ALIGNED_HEIGHT, ALIGNED_WIDTH, DATA_DIR, TARGET_ASPECT


def order_box_points(pts):
    pts = np.asarray(pts, dtype="float32")
    center = pts.mean(axis=0)

    # sort corners clockwise around center
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]

    # make sure the long side is horizontal
    edge_top = np.linalg.norm(ordered[1] - ordered[0])
    edge_right = np.linalg.norm(ordered[2] - ordered[1])
    if edge_right > edge_top:
        ordered = np.roll(ordered, -1, axis=0)

    return ordered


def evaluate_candidate(cnt, l_chan, img_area, min_bright):
    img_h, img_w = l_chan.shape
    area = cv2.contourArea(cnt)
    if not (0.03 * img_area <= area <= 0.72 * img_area):
        return None

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return None

    # ignore background contours touching image edges
    bx, by, bw, bh = cv2.boundingRect(hull)
    if bx <= 3 or by <= 3 or (bx + bw) >= (img_w - 4) or (by + bh) >= (img_h - 4):
        return None

    rect = cv2.minAreaRect(hull)
    rw, rh = rect[1]
    if rw == 0 or rh == 0:
        return None

    extent = hull_area / (rw * rh)
    if extent < 0.87:
        return None

    aspect = max(rw, rh) / min(rw, rh)
    if not (1.14 <= aspect <= 1.38):
        return None

    # compare brightness inside object vs outer ring around it
    mask_in = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(mask_in, [hull], -1, 255, thickness=-1)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask_ring = cv2.subtract(cv2.dilate(mask_in, kernel), mask_in)

    inside_vals = l_chan[mask_in == 255]
    ring_vals = l_chan[mask_ring == 255]
    if inside_vals.size == 0 or ring_vals.size == 0:
        return None

    inside_mean = float(inside_vals.mean())
    contrast = inside_mean - float(ring_vals.mean())
    if contrast < 18.0 or inside_mean < min_bright:
        return None

    aspect_err = abs(aspect - TARGET_ASPECT)
    score = contrast * (extent ** 2) / (1.0 + 5.0 * aspect_err)

    return {
        "rect": rect,
        "hull": hull,
        "area": hull_area,
        "center": np.array(rect[0], dtype="float32"),
        "score": score,
    }


def detect_and_align_mold(frame):
    img_h, img_w = frame.shape[:2]
    img_area = float(img_h * img_w)

    l_chan = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0]
    blurred = cv2.GaussianBlur(l_chan, (7, 7), 0)
    min_bright = float(np.percentile(blurred, 60))

    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = [int(otsu_val)] + list(range(105, 245, 8))

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    candidates = []
    for t in thresholds:
        _, thresh = cv2.threshold(blurred, t, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cand = evaluate_candidate(cnt, blurred, img_area, min_bright)
            if cand is not None:
                candidates.append(cand)

    if not candidates:
        return None, 0.0, None

    # drop inner cavity contours if the outer boundary is also found
    outer_only = []
    for cand in candidates:
        is_inner = False
        for other in candidates:
            if 0.18 * other["area"] <= cand["area"] <= 0.78 * other["area"]:
                pt = (float(cand["center"][0]), float(cand["center"][1]))
                if cv2.pointPolygonTest(other["hull"], pt, False) >= 0:
                    is_inner = True
                    break
        if not is_inner:
            outer_only.append(cand)

    best = max(outer_only or candidates, key=lambda c: c["score"])
    best_rect = best["rect"]

    src_pts = order_box_points(cv2.boxPoints(best_rect))

    # pad slightly outward so rounded corners don't get cut off
    center = src_pts.mean(axis=0)
    src_pts = center + (src_pts - center) * (1.0 + ALIGN_PAD_RATIO)

    dst_pts = np.array(
        [
            [0, 0],
            [ALIGNED_WIDTH - 1, 0],
            [ALIGNED_WIDTH - 1, ALIGNED_HEIGHT - 1],
            [0, ALIGNED_HEIGHT - 1],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    aligned = cv2.warpPerspective(frame, matrix, (ALIGNED_WIDTH, ALIGNED_HEIGHT))
    return aligned, best_rect[2], src_pts


def main():
    parser = argparse.ArgumentParser(description="Batch align and crop object images.")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "raw_clean", help="Raw input folder")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "aligned_clean", help="Aligned output folder")
    args = parser.parse_args()

    exts = {".png", ".jpg", ".jpeg"}
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise RuntimeError(f"No images found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    failed = []

    for img_path in paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        aligned, _, _ = detect_and_align_mold(frame)
        if aligned is None:
            failed.append(img_path.name)
            continue

        cv2.imwrite(str(args.output / img_path.name), aligned)
        ok_count += 1

    print(f"Aligned {ok_count}/{len(paths)} images -> {args.output}")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()