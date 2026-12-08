"""
Central configuration for the Foreign-Body CXR research project.

Edit the PATHS section (or set the environment variable FBX_DATASET_ROOT) before a full run.
Every other module reads settings with ``import config`` and ``config.NAME`` so that
``config.refresh()`` (called by main.py after parsing the command line) takes effect everywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# =====================================================================================
# MODE
# =====================================================================================
DEMO_MODE = False            # set by `python main.py --demo ...`
DEMO_MAX_IMAGES = 10         # demo mode uses at most this many original CXRs

# =====================================================================================
# PATHS  (keep the dataset OUTSIDE the source-code folder)
# =====================================================================================
# ---- YOUR DATASET: capstone_imp\FBA\pediatric_normal_single\pediatric_normal_single ----
# The Explorer breadcrumb hides the drive/parent folders, so edit ONLY the next line if your FBA folder is elsewhere
# (or set the environment variable FBX_FBA_DIR).
FBA_DIR = Path(os.environ.get("FBX_FBA_DIR", r"D:\capstone_imp\FBA"))
# "single_folder": ONE folder holding IM-0017-0001.png next to IM-0017-0001_mask.png (200 CXRs + 200 masks, no train/val/test)
# "split_folders": train/val/test directories (see below)
DATASET_LAYOUT = "single_folder"
SINGLE_FOLDER_DIR = FBA_DIR / "pediatric_normal_single" / "pediatric_normal_single"
OUTPUT_BASE = FBA_DIR / "FB_outputs" / "FB_outputs"   # all results of a full (non-demo) run are written here

DATASET_ROOT = Path(os.environ.get("FBX_DATASET_ROOT", str(SINGLE_FOLDER_DIR)))  # only used if DATASET_LAYOUT = "split_folders"
TRAIN_DIR_NAME = "train"
VAL_DIR_NAME = "val"
TEST_DIR_NAME = "test"
# Optional explicit overrides (None -> DATASET_ROOT / <name>)
TRAIN_DIR = None
VAL_DIR = None
TEST_DIR = None

# Accepted sub-folder names that hold CXRs / ground-truth masks (case-insensitive match)
CXR_DIR_NAMES = ["cxr", "images", "image", "img"]
MASK_DIR_NAMES = ["masks", "mask", "lung_masks", "lung masks", "segmentation", "gt"]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
# For flat folders (images and masks side by side) a file is a MASK if its stem ends with one of these
MASK_FILENAME_TOKENS = ["_mask", "_seg", "_gt", "_groundtruth", "_label", "_1"]
# Optional regex with ONE group extracting a patient id from the file stem, e.g. r"^(\d+)_" .
# When None, each original image is treated as its own group (split unit).
PATIENT_ID_REGEX = r"^IM-(\d+)-"   # IM-0017-0001 -> patient 0017 (all variants of a patient stay in one split)
ALLOW_MASK_RESIZE = True     # if mask/CXR sizes differ, resize the mask (nearest) and log a warning

DEMO_DATASET_ROOT = PROJECT_ROOT / "sample_data"

# =====================================================================================
# LUNG-SEGMENTATION MODEL  (settings recovered from reference/MobileNetV2_training_script.py)
# =====================================================================================
MODEL_PATH = PROJECT_ROOT / "weights" / "lung_model.h5"
TRAINING_SCRIPT_PATH = PROJECT_ROOT / "reference" / "MobileNetV2_training_script.py"
MODEL_INPUT_SIZE = 160
USE_CLAHE = True             # the training script applies CLAHE(2.0, (8, 8)) before resizing
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
SEG_THRESHOLD = 0.5
POSTPROCESS = True           # training script: close then open with a 5x5 kernel
POSTPROCESS_KERNEL = 5
SEG_BATCH_SIZE = 8
NSD_TOLERANCE_PX = 2.0       # configurable; NOT a clinically validated threshold

# =====================================================================================
# HARDWARE
# =====================================================================================
DEVICE_PREFERENCE = "auto"   # "auto" -> GPU if one is visible, else CPU;  "cpu" -> force CPU
CPU_THREADS = 0              # 0 -> TensorFlow default

# =====================================================================================
# SYNTHETIC FOREIGN BODIES
# =====================================================================================
RANDOM_SEED = 42
N_VARIANTS_PER_IMAGE = 24
GENERATION_MODE = "controlled"          # "controlled" (balanced factorial sampling) or "random"
CONTROLLED_FIXED = {}                   # e.g. {"shape": "circle", "opacity": "high"} to pin factors
GENERATE_SPLITS = ["train", "val", "test"]   # splits for which synthetic images are created

SHAPES = ["circle", "ellipse", "rectangle", "polygon", "elongated"]
# Object scale = fraction of the TARGET LUNG's bounding-box height (not fixed pixels)
SIZES = {"small": 0.06, "medium": 0.10, "large": 0.16}
# Compositing alpha (synthetic opacity, NOT calibrated radiographic attenuation)
OPACITIES = {"low": 0.25, "medium": 0.50, "high": 0.85}
ORIENTATIONS = {"horizontal": 0.0, "vertical": 90.0, "diagonal": 45.0}   # degrees
ORIENTATION_JITTER_DEG = 8.0
QUADRANTS = ["left_upper", "left_lower", "right_upper", "right_lower"]   # class order 0..3
FOREIGN_BODY_INTENSITY = 255            # grey level blended in (radiopaque = bright)
EDGE_SOFTNESS_SIGMA = 1.0               # Gaussian edge softening of the blended object (px)
PLACEMENT_MARGIN_PX = 3                 # object must stay this far inside its quadrant region
PLACEMENT_ATTEMPTS = 5                  # re-draw shape/orientation jitter this many times
SAVE_INSERTION_PANELS = 12              # number of 5-panel insertion previews to save

# =====================================================================================
# BOUNDARY-OVERLAP EXPERIMENT (objects that CROSS the lung boundary)
# =====================================================================================
BOUNDARY_OVERLAP_FRACTIONS = [0.25, 0.50, 0.75]   # share of the object's AREA that overlaps the lung
BOUNDARY_FRACTION_MEANS = "inside"                # "inside": 0.25 = 25% of the object is inside the lung, 75% sticks out
                                                  # "outside": 0.25 = 25% of the object sticks out of the lung
BOUNDARY_FRACTION_TOLERANCE = 0.04                # accepted deviation of the achieved fraction from the target (+/-)
BOUNDARY_COMBOS_PER_IMAGE = 8                     # attribute combinations per original; EACH is rendered at EVERY overlap level
                                                  # (24 synthetic images per original with 3 levels) - same object, different overlap

# =====================================================================================
# LUNG GEOMETRY CONVENTIONS
# =====================================================================================
# Standard PA/AP radiograph display: the patient's RIGHT lung appears on the IMAGE LEFT.
# Verify with the laterality panels in outputs/graphs (look for the 'R' marker in the CXR).
PATIENT_RIGHT_ON_IMAGE_LEFT = True
UPPER_LOWER_SPLIT = "bbox_mid"          # each lung is split at the vertical middle of its bounding box
MIN_LUNG_COMPONENT_FRACTION = 0.05      # ignore connected components smaller than this fraction of lung area

# =====================================================================================
# BOUNDARY-DISTANCE CATEGORIES
# =====================================================================================
# Normalised distance = distance / (inscribed radius of the lung). 0 = on the boundary, 1 = deepest point.
DISTANCE_CATEGORY_THRESHOLDS = (0.33, 0.66)   # <=0.33 peripheral, <=0.66 intermediate, else central
DISTANCE_CATEGORY_BASIS = "centroid"          # "centroid" or "min"
PIXEL_SPACING_MM = None                       # unknown -> report pixels / normalised units only

# =====================================================================================
# EVALUATION / STATISTICS
# =====================================================================================
EVAL_SPLITS = ["test"]       # robustness evaluation split(s); demo mode uses everything
ALPHA = 0.05
CI_LEVEL = 0.95
N_BOOTSTRAP = 2000

# =====================================================================================
# QUADRANT CLASSIFIER (Experiment B)
# =====================================================================================
CLASSIFIER_INPUT_SIZE = 160
CLASSIFIER_EPOCHS = 15
CLASSIFIER_BATCH_SIZE = 16
CLASSIFIER_LR = 1e-3
CLASSIFIER_WEIGHTS = "imagenet"   # "imagenet" or "none" (falls back to none, with a warning, if offline)
CLASSIFIER_FINE_TUNE_EPOCHS = 0
CLASSIFIER_PATIENCE = 4
CLASSIFIER_SPLIT_RATIOS = (0.7, 0.15, 0.15)   # only used when the dataset has no train/val/test folders

# =====================================================================================
# DERIVED PATHS (recomputed by refresh())
# =====================================================================================
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def refresh() -> None:
    """Recompute every derived path. Call after changing DEMO_MODE / DATASET_ROOT."""
    g = globals()
    g["OUTPUT_ROOT"] = PROJECT_ROOT / "outputs_demo" if g["DEMO_MODE"] else Path(g["OUTPUT_BASE"] or PROJECT_ROOT / "outputs")
    root = g["OUTPUT_ROOT"]
    g["PRED_DIR"] = root / "predictions"
    g["SYNTH_IMG_DIR"] = root / "synthetic_images"
    g["SYNTH_MASK_DIR"] = root / "synthetic_masks"
    g["ANNOT_DIR"] = root / "annotations"
    g["EXCEL_DIR"] = root / "excel"
    g["GRAPH_DIR"] = root / "graphs"
    g["REPORT_DIR"] = root / "reports"
    g["CLF_DIR"] = root / "classifier"
    g["LOG_DIR"] = root / "logs"
    g["BOUNDARY_IMG_DIR"] = root / "boundary_synthetic_images"
    g["BOUNDARY_MASK_DIR"] = root / "boundary_synthetic_masks"
    g["BOUNDARY_PRED_DIR"] = root / "predictions" / "boundary"
    g["BOUNDARY_GRAPH_DIR"] = root / "graphs" / "boundary_overlap"
    g["STATE_FILE"] = root / "pipeline_state.json"
    single = g["DATASET_LAYOUT"] == "single_folder"
    g["EFFECTIVE_DATASET_ROOT"] = g["DEMO_DATASET_ROOT"] if g["DEMO_MODE"] else Path(g["SINGLE_FOLDER_DIR"] if single else g["DATASET_ROOT"])


def split_dirs() -> dict:
    root = EFFECTIVE_DATASET_ROOT
    if DEMO_MODE:
        return {"demo": root}
    if DATASET_LAYOUT == "single_folder":
        return {"all": root}
    return {
        "train": Path(TRAIN_DIR) if TRAIN_DIR else root / TRAIN_DIR_NAME,
        "val": Path(VAL_DIR) if VAL_DIR else root / VAL_DIR_NAME,
        "test": Path(TEST_DIR) if TEST_DIR else root / TEST_DIR_NAME,
    }


def eval_splits() -> list:
    if DATASET_LAYOUT == "single_folder" and not DEMO_MODE:
        return ["all"]
    return ["demo"] if DEMO_MODE else list(EVAL_SPLITS)


def generate_splits() -> list:
    if DATASET_LAYOUT == "single_folder" and not DEMO_MODE:
        return ["all"]
    return ["demo"] if DEMO_MODE else list(GENERATE_SPLITS)


def ensure_dirs() -> None:
    for d in (PRED_DIR, SYNTH_IMG_DIR, SYNTH_MASK_DIR, ANNOT_DIR, EXCEL_DIR, GRAPH_DIR, REPORT_DIR, CLF_DIR, LOG_DIR,
              BOUNDARY_IMG_DIR, BOUNDARY_MASK_DIR, BOUNDARY_PRED_DIR, BOUNDARY_GRAPH_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


refresh()
