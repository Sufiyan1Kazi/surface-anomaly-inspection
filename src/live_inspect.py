import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "YOLOX")):
    if p not in sys.path:
        sys.path.insert(0, p)

from yolox.data.data_augment import preproc
from yolox.exp import get_exp
from yolox.utils import postprocess

from config import (
    CROP_PAD_RATIO,
    DEFAULT_THRESHOLD,
    MAX_DISPLAY_WIDTH,
    PATCHCORE_MODEL,
    RESULTS_DIR,
    YOLOX_CONF,
    YOLOX_EXP_FILE,
    YOLOX_NMS,
    YOLOX_WEIGHTS,
)
from src.align_crop import detect_and_align_mold
from src.camera import IDSCamera
from src.preprocess import preprocess_bgr
from src.train_patchcore import PatchCoreExtractor, compute_anomaly_map

WIN_NAME = "Surface Anomaly Inspection"


class YOLOXMoldDetector:
    def __init__(self, exp_file, ckpt_path, device):
        self.device = device
        self.exp = get_exp(str(exp_file), None)
        self.test_size = self.exp.test_size

        self.model = self.exp.get_model().to(self.device)
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        if self.device.type == "cuda":
            self.model.half()

    @torch.no_grad()
    def detect(self, frame):
        img, ratio = preproc(frame, self.test_size)
        tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.device.type == "cuda" else tensor.float()

        outputs = postprocess(
            self.model(tensor),
            num_classes=self.exp.num_classes,
            conf_thre=YOLOX_CONF,
            nms_thre=YOLOX_NMS,
        )

        if outputs[0] is None or len(outputs[0]) == 0:
            return None

        det = outputs[0].cpu().numpy()
        scores = det[:, 4] * det[:, 5]
        best_idx = int(np.argmax(scores))
        box = det[best_idx, :4] / ratio
        return box.astype(np.float32), float(scores[best_idx])


def pad_and_crop(frame, box, pad_ratio):
    img_h, img_w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1

    px1 = max(0, int(round(x1 - bw * pad_ratio)))
    py1 = max(0, int(round(y1 - bh * pad_ratio)))
    px2 = min(img_w, int(round(x2 + bw * pad_ratio)))
    py2 = min(img_h, int(round(y2 + bh * pad_ratio)))
    return frame[py1:py2, px1:px2].copy(), (px1, py1)


def render_anomaly_overlay(bgr_img, amap_np, threshold):
    low = threshold * 0.70
    high = threshold * 1.45
    norm_map = np.clip((amap_np - low) / (high - low + 1e-6), 0.0, 1.0)
    heatmap = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(bgr_img, 0.55, heatmap, 0.45, 0)

    # draw yellow contour around pixels exceeding threshold
    mask = (amap_np > threshold).astype(np.uint8)
    if np.any(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2, cv2.LINE_AA)
    return overlay


class OperatorUI:
    def __init__(self, threshold, camera_label):
        self.threshold = threshold
        self.camera_label = camera_label
        self.W, self.H = 1600, 900

    def render(self, raw_frame, res, recording=False):
        canvas = np.full((self.H, self.W, 3), (16, 18, 24), dtype=np.uint8)

        # top bar
        cv2.rectangle(canvas, (0, 0), (self.W, 68), (28, 32, 42), -1)
        cv2.line(canvas, (0, 68), (self.W, 68), (55, 62, 78), 1)
        cv2.putText(canvas, "SURFACE ANOMALY INSPECTION", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (248, 250, 252), 2, cv2.LINE_AA)

        rec_tag = "  |  [REC]" if recording else ""
        cv2.putText(
            canvas,
            f"{self.camera_label}{rec_tag}",
            (self.W - 560, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (90, 90, 255) if recording else (125, 215, 255),
            2,
            cv2.LINE_AA,
        )

        # 3 panels
        panel_w, panel_h = 504, 404
        top_y, img_y = 88, 124
        xs = [24, 548, 1072]
        titles = ["1. RAW FEED & YOLOX", "2. PERSPECTIVE ALIGNED", "3. PATCHCORE ANOMALY HEATMAP"]

        for x, title in zip(xs, titles):
            cv2.rectangle(canvas, (x, top_y), (x + panel_w, img_y), (34, 39, 50), -1)
            cv2.putText(canvas, title, (x + 14, top_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (215, 222, 235), 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (x, img_y), (x + panel_w, img_y + panel_h), (24, 27, 35), -1)

        # panel 1: camera feed + detection box + alignment polygon
        cam_view, scale, x_off, y_off = self._fit(raw_frame, panel_w, panel_h)
        if res["bbox"] is not None:
            x1, y1, x2, y2 = res["bbox"]
            sx1, sy1 = int(x1 * scale + x_off), int(y1 * scale + y_off)
            sx2, sy2 = int(x2 * scale + x_off), int(y2 * scale + y_off)
            box_color = (60, 75, 245) if res["state"] == "DEFECT" else (65, 215, 95)
            cv2.rectangle(cam_view, (sx1, sy1), (sx2, sy2), box_color, 2)
            cv2.putText(cam_view, f"YOLOX ({res['yolox_conf']:.2f})", (sx1, max(22, sy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2, cv2.LINE_AA)

            if res["aligned_pts"] is not None:
                pts = res["aligned_pts"].copy()
                pts[:, 0] = pts[:, 0] * scale + x_off
                pts[:, 1] = pts[:, 1] * scale + y_off
                cv2.polylines(cam_view, [pts.astype(np.int32)], isClosed=True, color=(0, 255, 110), thickness=2, lineType=cv2.LINE_AA)

        canvas[img_y:img_y + panel_h, xs[0]:xs[0] + panel_w] = cam_view

        # panel 2: perspective-aligned surface
        if res["crop_bgr"] is not None:
            aligned_panel, _, _, _ = self._fit(res["crop_bgr"], panel_w, panel_h)
            canvas[img_y:img_y + panel_h, xs[1]:xs[1] + panel_w] = aligned_panel
        else:
            cv2.putText(canvas, "Waiting for alignment...", (xs[1] + 115, img_y + panel_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 160, 178), 2, cv2.LINE_AA)

        # panel 3: patchcore heatmap
        if res["overlay_bgr"] is not None:
            heat_panel, _, _, _ = self._fit(res["overlay_bgr"], panel_w, panel_h)
            self._draw_colorbar(heat_panel)
            canvas[img_y:img_y + panel_h, xs[2]:xs[2] + panel_w] = heat_panel
        else:
            cv2.putText(canvas, "Awaiting PatchCore...", (xs[2] + 125, img_y + panel_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 160, 178), 2, cv2.LINE_AA)

        # bottom status and score gauge
        card_y1, card_y2 = 550, 822
        cv2.rectangle(canvas, (24, card_y1), (self.W - 24, card_y2), (26, 30, 40), -1)
        cv2.rectangle(canvas, (24, card_y1), (self.W - 24, card_y2), (52, 58, 74), 1)

        state = res["state"]
        if state in ("CLEAN", "DEFECT"):
            verdict_bg = (40, 46, 215) if state == "DEFECT" else (38, 162, 68)
            verdict_text = "FAIL  -  DEFECT DETECTED" if state == "DEFECT" else "PASS  -  CLEAN SURFACE"
            note = (
                "Surface anomaly exceeds threshold - part flagged for operator review."
                if state == "DEFECT"
                else "All surface patches match clean reference within tolerance."
            )
            self._draw_score_gauge(canvas, 800, card_y1 + 22, self.W - 48, card_y2 - 22, res["score"])
        elif state == "ALIGN_FAIL":
            verdict_bg = (35, 130, 210)
            verdict_text = "RETRY  -  ALIGNMENT FAILED"
            note = "Object detected, but outer boundary could not be aligned cleanly."
        else:
            verdict_bg = (55, 62, 78)
            verdict_text = "WAITING  -  NO OBJECT"
            note = "Place object in camera field of view to begin inspection."

        cv2.rectangle(canvas, (46, card_y1 + 22), (760, card_y1 + 112), verdict_bg, -1)
        cv2.putText(canvas, verdict_text, (68, card_y1 + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.10, (255, 255, 255), 3, cv2.LINE_AA)

        latency_line = (
            f"YOLOX: {res['yolox_ms']:.1f} ms  |  Align: {res['align_ms']:.1f} ms  |  "
            f"PatchCore: {res['patchcore_ms']:.1f} ms  |  Total: {res['total_ms']:.1f} ms ({res['fps']:.1f} FPS)"
        )
        cv2.putText(canvas, latency_line, (48, card_y1 + 154), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (205, 212, 226), 1, cv2.LINE_AA)
        cv2.putText(canvas, note, (48, card_y1 + 194), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (150, 160, 178), 1, cv2.LINE_AA)

        # footer
        cv2.rectangle(canvas, (0, self.H - 46), (self.W, self.H), (24, 28, 36), -1)
        cv2.putText(
            canvas,
            "Controls:   [S] Save Snapshot + CSV/JSON Log      [R] Toggle Video Recording      [Q] Quit",
            (28, self.H - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (158, 168, 185),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _draw_score_gauge(self, canvas, x1, y1, x2, y2, score):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 23, 31), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (48, 54, 70), 1)

        thr = self.threshold
        max_scale = max(thr * 2.0, score * 1.15, 0.80)
        val_color = (75, 85, 250) if score > thr else (75, 220, 105)

        cv2.putText(canvas, "ANOMALY SCORE GAUGE", (x1 + 22, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 208, 222), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Score: {score:.3f}  (Threshold: {thr:.3f})", (x1 + 335, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, val_color, 2, cv2.LINE_AA)

        bx1, by1, bx2, by2 = x1 + 22, y1 + 74, x2 - 22, y1 + 116
        bar_w = bx2 - bx1
        thr_x = bx1 + int(bar_w * min(0.95, thr / max_scale))

        cv2.rectangle(canvas, (bx1, by1), (thr_x, by2), (30, 52, 38), -1)
        cv2.rectangle(canvas, (thr_x, by1), (bx2, by2), (58, 30, 34), -1)

        score_x = bx1 + int(bar_w * min(1.0, max(0.0, score / max_scale)))
        cv2.rectangle(canvas, (bx1, by1 + 6), (score_x, by2 - 6), val_color, -1)
        cv2.line(canvas, (thr_x, by1 - 10), (thr_x, by2 + 10), (255, 255, 255), 3)

        cv2.putText(canvas, "CLEAN ZONE", (bx1, by2 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 210, 130), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"THR ({thr:.3f})", (max(bx1, thr_x - 48), by1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "DEFECT ZONE", (bx2 - 118, by2 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 125, 245), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_colorbar(panel):
        grad = np.linspace(0, 255, 120, dtype=np.uint8).reshape(1, 120)
        bar = cv2.resize(cv2.applyColorMap(grad, cv2.COLORMAP_JET), (120, 12))
        y0, x0 = panel.shape[0] - 26, panel.shape[1] - 185
        cv2.rectangle(panel, (x0 - 44, y0 - 6), (x0 + 174, y0 + 18), (20, 22, 28), -1)
        panel[y0:y0 + 12, x0:x0 + 120] = bar
        cv2.putText(panel, "Low", (x0 - 38, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(panel, "High", (x0 + 126, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 225, 235), 1, cv2.LINE_AA)

    @staticmethod
    def _fit(img, box_w, box_h):
        h, w = img.shape[:2]
        scale = min(box_w / max(1, w), box_h / max(1, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.full((box_h, box_w, 3), (20, 23, 30), dtype=np.uint8)
        y_off, x_off = (box_h - nh) // 2, (box_w - nw) // 2
        out[y_off:y_off + nh, x_off:x_off + nw] = resized
        return out, scale, x_off, y_off


def log_snapshot(ui_frame, cam, patchcore_name, res, threshold):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts_unix = int(time.time())
    cam_tag = cam.model_name.replace(" ", "_")
    stem = f"snap_{cam_tag}_{ts_unix}_{res['state'].lower()}"

    img_file = RESULTS_DIR / f"{stem}.png"
    json_file = RESULTS_DIR / f"{stem}.json"
    csv_file = RESULTS_DIR / "live_benchmark_log.csv"

    cv2.imwrite(str(img_file), ui_frame)

    score = res["score"]
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "camera_model": cam.model_name,
        "camera_serial": cam.serial_number,
        "patchcore_model": patchcore_name,
        "prediction": res["state"],
        "yolox_confidence": round(res["yolox_conf"], 4),
        "anomaly_score": round(score, 4) if score is not None else None,
        "threshold": round(threshold, 4),
        "margin": round(score - threshold, 4) if score is not None else None,
        "ms_yolox": round(res["yolox_ms"], 2),
        "ms_align": round(res["align_ms"], 2),
        "ms_patchcore": round(res["patchcore_ms"], 2),
        "ms_total_pipeline": round(res["total_ms"], 2),
        "fps": round(res["fps"], 1),
        "image_file": img_file.name,
    }
    json_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    write_header = not csv_file.exists()
    with csv_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    print(f"[Saved] {img_file.name} + {json_file.name}")


def main():
    parser = argparse.ArgumentParser(description="Live 3-stage surface anomaly inspection.")
    parser.add_argument("--source", type=str, default=None, help="Optional image folder or video file instead of camera")
    parser.add_argument("--cam", type=int, default=None, help="UVC camera index if needed")
    parser.add_argument("--yolox", type=Path, default=YOLOX_WEIGHTS, help="Trained YOLOX weights (.pth)")
    parser.add_argument("--model", type=Path, default=PATCHCORE_MODEL, help="Trained PatchCore model (.pt)")
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold saved in PatchCore .pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Device: {device}")

    detector = YOLOXMoldDetector(YOLOX_EXP_FILE, args.yolox, device)
    ckpt = torch.load(args.model, map_location=device, weights_only=True)
    memory_bank = ckpt["memory_bank"].to(device)
    threshold = float(args.threshold) if args.threshold is not None else float(ckpt.get("threshold", DEFAULT_THRESHOLD))
    extractor = PatchCoreExtractor(device)
    print(f"[Init] Loaded {args.model.name} (threshold = {threshold:.4f})")

    cam = IDSCamera(preferred_uvc_index=args.cam, source=args.source)
    ui = OperatorUI(threshold=threshold, camera_label=cam.model_name)
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    rec_frames = []
    recording = False

    try:
        while True:
            t0 = time.perf_counter()
            frame = cam.read()
            if frame is None:
                continue

            # 1. yolox localization
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_y0 = time.perf_counter()
            det = detector.detect(frame)
            if device.type == "cuda":
                torch.cuda.synchronize()
            yolox_ms = (time.perf_counter() - t_y0) * 1000.0

            res = {
                "state": "NO_OBJECT",
                "bbox": None,
                "yolox_conf": 0.0,
                "aligned_pts": None,
                "crop_bgr": None,
                "overlay_bgr": None,
                "score": None,
                "yolox_ms": yolox_ms,
                "align_ms": 0.0,
                "patchcore_ms": 0.0,
                "total_ms": yolox_ms,
                "fps": 0.0,
            }

            if det is not None:
                box, conf = det
                res["bbox"] = tuple(box.astype(int))
                res["yolox_conf"] = conf

                # 2. perspective alignment
                t_a0 = time.perf_counter()
                padded_crop, (ox, oy) = pad_and_crop(frame, box, CROP_PAD_RATIO)
                aligned, _, src_pts = detect_and_align_mold(padded_crop)
                res["align_ms"] = (time.perf_counter() - t_a0) * 1000.0

                if aligned is not None:
                    res["crop_bgr"] = aligned
                    if src_pts is not None:
                        res["aligned_pts"] = src_pts + np.array([ox, oy], dtype=np.float32)

                    # 3. patchcore scoring
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_p0 = time.perf_counter()
                    bgr_norm, tensor = preprocess_bgr(aligned)
                    score, amap = compute_anomaly_map(extractor, memory_bank, tensor)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    res["patchcore_ms"] = (time.perf_counter() - t_p0) * 1000.0

                    amap_np = cv2.GaussianBlur(amap.numpy(), (0, 0), sigmaX=4.0)
                    res["overlay_bgr"] = render_anomaly_overlay(bgr_norm, amap_np, threshold)
                    res["score"] = score
                    res["state"] = "DEFECT" if score > threshold else "CLEAN"
                else:
                    res["state"] = "ALIGN_FAIL"

            cycle_ms = (time.perf_counter() - t0) * 1000.0
            res["total_ms"] = res["yolox_ms"] + res["align_ms"] + res["patchcore_ms"]
            res["fps"] = 1000.0 / max(1e-3, cycle_ms)

            ui_frame = ui.render(frame, res, recording=recording)

            if recording:
                # repeat frame so recorded video matches wall-clock speed at 20 fps
                repeat = max(1, int(round((cycle_ms / 1000.0) * 20)))
                rec_frames.extend([ui_frame] * repeat)

            disp_scale = min(1.0, MAX_DISPLAY_WIDTH / ui_frame.shape[1])
            preview = cv2.resize(ui_frame, (0, 0), fx=disp_scale, fy=disp_scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(WIN_NAME, preview)

            wait_ms = 500 if cam.mode == "folder" else 1
            key = cv2.waitKey(wait_ms) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                log_snapshot(ui_frame, cam, args.model.name, res, threshold)
            elif key in (ord("r"), ord("R")):
                if not recording:
                    recording = True
                    rec_frames = []
                    print("[Recording] Started...")
                else:
                    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                    vid_path = RESULTS_DIR / f"inspection_demo_{int(time.time())}.mp4"
                    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (ui.W, ui.H))
                    for f in rec_frames:
                        writer.write(f)
                    writer.release()
                    print(f"[Recording] Saved {vid_path.name} ({len(rec_frames) / 20.0:.1f}s)")
                    recording = False
                    rec_frames = []
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()