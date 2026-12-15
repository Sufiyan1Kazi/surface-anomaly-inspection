# Industrial Surface Anomaly Inspection Pipeline

Implementation Guide for Industrial Surface Anomaly Inspection:

1. **Object Localisation (`YOLOX-Nano`)** – Finds the target object in the camera view.
2. **Perspective Alignment (`OpenCV`)** – Straightens and crops the inspection surface to fixed dimensions.
3. **Anomaly Detection (`PatchCore`)** – Compares surface patches against a clean reference memory bank to output an anomaly score, heatmap, and `PASS / FAIL` decision.

---

## 1. Prerequisites

Before setting up the repository, make sure the workstation has:

- **Python 3.10 or 3.11** (recommended for PyTorch and YOLOX compatibility)
- **Git** (to clone the upstream YOLOX repository)
- **Microsoft C++ Build Tools** on Windows (required when building YOLOX from source)
- **NVIDIA GPU + CUDA drivers** (optional, recommended for real-time inference speed)

---

## 2. Setup

### Create Environment & Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Clone & Install YOLOX

```bash
git clone [https://github.com/Megvii-BaseDetection/YOLOX.git](https://github.com/Megvii-BaseDetection/YOLOX.git)
pip install -v -e YOLOX --no-build-isolation
```

### Camera Drivers (Optional: IDS GigE / USB3 Vision)

- **Standard USB (UVC) cameras:** Work automatically with OpenCV—skip this step.
- **IDS industrial cameras:**
  1. Download and install the **IDS peak SDK** from the IDS Imaging website (`en.ids-imaging.com`).
  2. Install the two Python wheel files from the default SDK folder into your activated `.venv` (press `Tab` after `ids_peak-` and `ids_peak_ipl-` to autocomplete the exact version filename):
     ```bash
     pip install C:\Program Files\IDS\ids_peak\generic_sdk\api\binding\python\wheel\x86_64\ids_peak-<version>.whl
     pip install C:\Program Files\IDS\ids_peak\generic_sdk\ipl\binding\python\wheel\x86_64\ids_peak_ipl-<version>.whl
     ```

### Configure Your Station (`config.py`)

Before capturing images, open `config.py` and adjust:

- `TARGET_ASPECT`, `ALIGNED_WIDTH`, and `ALIGNED_HEIGHT` to match your part's physical width-to-height ratio (default `35.5 / 28.5` for the prototype mould).
- `EXPOSURE_US` and `GAIN_DB` if using an IDS camera and you want fixed exposure/gain values in code.

---

## 3. Pipeline Execution Order

### Step 1: Capture Images

Mount the camera, lock focus and lighting, and capture three datasets (`[SPACE]` saves a frame, `[Q]` quits; add `--cam 1` if your external USB camera is not index `0`):

```bash
python src/capture_images.py --out data/raw_yolox
python src/capture_images.py --out data/raw_clean
python src/capture_images.py --out data/raw_defect
```

_(Prefix empty background-only images in `data/raw_yolox` with `True_negative_`.)\_

### Step 2: Prepare Labels & Train YOLOX-Nano

1. **Download pretrained weights:** Go to the official YOLOX GitHub Releases page (`https://github.com/Megvii-BaseDetection/YOLOX/releases`), download `yolox_nano.pth`, and place it in the project root folder (`industrial-surface-anomaly-inspection/yolox_nano.pth`).

2. **Generate COCO training labels:**
   - **For high-contrast rectangular parts** (uses automatic boundary detection):
     ```bash
     python src/auto_label.py
     python src/create_negatives.py
     python src/yolox_to_coco.py
     ```
   - **For irregular or low-contrast parts:** Label bounding boxes manually in LabelImg or CVAT (YOLO `.txt` format) into `data/yolox_labeled/images` and `data/yolox_labeled/labels`, then run:
     ```bash
     python src/yolox_to_coco.py
     ```

3. **Train YOLOX-Nano:**
   ```bash
   python YOLOX/tools/train.py -f src/exp_yolox_nano.py -d 1 -b 8 --fp16 -c yolox_nano.pth
   ```
   Copy `YOLOX_outputs/exp_yolox_nano/best_ckpt.pth` to `models/yolox_best.pth`.

### Step 3: Align & Crop Clean and Defect Images

```bash
python src/align_crop.py --input data/raw_clean --output data/aligned_clean
python src/align_crop.py --input data/raw_defect --output data/aligned_defect
```

_(If your part is not rectangular, adapt `detect_and_align_mold()` in `src/align_crop.py` to your part's geometry.)_

### Step 4: Build the PatchCore Memory Bank

Move ~15–20 aligned clean images from `data/aligned_clean` into `data/aligned_clean_test` for final testing, then build the memory bank and calibrate the anomaly threshold:

```bash
python src/train_patchcore.py --data data/aligned_clean --out models/patchcore_model.pt
```

### Step 5: Run Live Inspection

Launch the 3-panel operator interface (`[S]` saves snapshot + CSV/JSON log, `[R]` starts/stops MP4 video recording, `[Q]` quits):

```bash
python src/live_inspect.py
```

_(To test offline without a camera, pass a folder of images or a video file: `python src/live_inspect.py --source data/raw_defect`.)_

### Step 6: Evaluate Offline Accuracy & Heatmaps

```bash
python src/evaluate.py --clean data/aligned_clean_test --defect data/aligned_defect
```

Outputs AUROC, F1-score, confusion matrix, and side-by-side heatmaps in `results/eval/`.
