import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, PATCHCORE_MODEL, RESULTS_DIR
from src.preprocess import load_and_preprocess
from src.train_patchcore import PatchCoreExtractor, compute_anomaly_map


def save_visualization(out_path, bgr_img, amap, score, threshold, true_label):
    norm = np.clip(amap / (threshold * 1.6 + 1e-6), 0.0, 1.0)
    heatmap = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(bgr_img, 0.55, heatmap, 0.45, 0)

    pred = 1 if score > threshold else 0
    status = f"Pred: {'DEFECT' if pred else 'CLEAN'} ({score:.3f} / thr {threshold:.3f})"
    actual = f"Actual: {'DEFECT' if true_label else 'CLEAN'}"
    color = (0, 0, 255) if pred else (0, 220, 0)

    panel = np.hstack([bgr_img, heatmap, overlay])
    cv2.putText(panel, f"{actual} | {status}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imwrite(str(out_path), panel)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PatchCore on unseen clean and defect images.")
    parser.add_argument("--model", type=Path, default=PATCHCORE_MODEL, help="PatchCore .pt checkpoint")
    parser.add_argument("--clean", type=Path, default=DATA_DIR / "aligned_clean_test", help="Clean test folder")
    parser.add_argument("--defect", type=Path, default=DATA_DIR / "aligned_defect", help="Defect test folder")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "eval", help="Output folder")
    args = parser.parse_args()

    if not args.model.exists():
        raise RuntimeError(f"Model not found: {args.model}. Run train_patchcore.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location=device, weights_only=True)
    memory_bank = ckpt["memory_bank"].to(device)
    threshold = float(ckpt["threshold"])

    extractor = PatchCoreExtractor(device)
    args.out.mkdir(parents=True, exist_ok=True)

    test_items = []
    exts = {".png", ".jpg", ".jpeg"}

    if args.clean.exists():
        for p in sorted(args.clean.iterdir()):
            if p.suffix.lower() in exts:
                test_items.append((p, 0, "clean"))

    if args.defect.exists():
        for p in sorted(args.defect.iterdir()):
            if p.suffix.lower() in exts:
                parts = p.stem.lower().split("_")
                group = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
                test_items.append((p, 1, group))

    if not test_items:
        raise RuntimeError(f"No images found in {args.clean} or {args.defect}")

    y_true, y_pred, y_scores = [], [], []
    groups = defaultdict(list)
    times_ms = []

    for img_path, label, group in test_items:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        bgr_img, tensor = load_and_preprocess(img_path)
        score, amap = compute_anomaly_map(extractor, memory_bank, tensor)

        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        amap_np = cv2.GaussianBlur(amap.numpy(), (0, 0), sigmaX=4.0)
        pred = 1 if score > threshold else 0

        y_true.append(label)
        y_pred.append(pred)
        y_scores.append(score)
        groups[group].append((img_path.name, score, pred))

        save_visualization(args.out / f"{group}_{img_path.name}", bgr_img, amap_np, score, threshold, label)

    avg_ms = sum(times_ms[1:]) / max(1, len(times_ms) - 1) if len(times_ms) > 1 else times_ms[0]
    print(f"\nEvaluated {len(test_items)} images | Avg latency: {avg_ms:.1f} ms")
    print(f"Threshold: {threshold:.4f}\n")

    for group, items in groups.items():
        flagged = sum(pr for _, _, pr in items)
        mean_s = sum(sc for _, sc, _ in items) / len(items)
        print(f"Group [{group}]: {flagged}/{len(items)} defect | mean score: {mean_s:.4f}")

    if len(set(y_true)) == 2:
        auroc = roc_auc_score(y_true, y_scores)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        print(f"\nPrecision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | AUROC: {auroc:.4f}")
        print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
    else:
        print(f"\nAdd both clean and defect images to {args.clean} and {args.defect} for AUROC/F1.")

    print(f"Saved results to: {args.out.resolve()}")


if __name__ == "__main__":
    main()