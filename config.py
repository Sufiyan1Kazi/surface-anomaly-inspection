from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
YOLOX_REPO = PROJECT_ROOT / "YOLOX"

# model paths
YOLOX_EXP_FILE = PROJECT_ROOT / "src" / "exp_yolox_nano.py"
YOLOX_WEIGHTS = MODELS_DIR / "yolox_best.pth"
PATCHCORE_MODEL = MODELS_DIR / "patchcore_model.pt"

# camera settings (set to None to keep camera software defaults)
EXPOSURE_US = None
GAIN_DB = None

# object geometry and aligned output size (35.5 x 28.5 cm prototype ratio)
TARGET_ASPECT = 35.5 / 28.5
ALIGNED_WIDTH = 1000
ALIGNED_HEIGHT = 800
ALIGN_PAD_RATIO = 0.015

# yolox inference and crop margin before alignment
YOLOX_CONF = 0.50
YOLOX_NMS = 0.45
CROP_PAD_RATIO = 0.15

# patchcore input size and fallback threshold
PATCHCORE_WIDTH = 320
PATCHCORE_HEIGHT = 256
DEFAULT_THRESHOLD = 0.4345

# preview window max width
MAX_DISPLAY_WIDTH = 1360