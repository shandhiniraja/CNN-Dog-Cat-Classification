"""Central configuration: paths, hyperparameters, and model metadata."""
from pathlib import Path

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "dog_cat_cnn.keras"
HISTORY_CSV = MODELS_DIR / "training_history.csv"
HISTORY_PLOT = MODELS_DIR / "training_history.png"
CONFUSION_MATRIX_PLOT = MODELS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_CSV = MODELS_DIR / "classification_report.csv"
TEST_METRICS_JSON = MODELS_DIR / "test_metrics.json"
RESULTS_SUMMARY_MD = MODELS_DIR / "results_summary.md"

# ---------- Image settings ----------
IMG_HEIGHT = 150
IMG_WIDTH = 150
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, CHANNELS)
ALLOWED_IMAGE_TYPES = ("jpg", "jpeg", "png")

# ---------- Classes (alphabetical => cat=0, dog=1; sigmoid output = P(dog)) ----------
CLASS_NAMES = ["cat", "dog"]
CLASS_LABELS = [name.capitalize() for name in CLASS_NAMES]
DECISION_THRESHOLD = 0.5
HIGH_CONFIDENCE_THRESHOLD = 85.0
LOW_CONFIDENCE_THRESHOLD = 60.0

# ---------- Training ----------
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.5
SEED = 42

# ---------- Dataset split ----------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15  # remaining 15% is the test set
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

# ---------- UI / App ----------
APP_TITLE = "PawsAI Studio | Dog vs Cat CNN"
MAX_HISTORY_ITEMS = 50
