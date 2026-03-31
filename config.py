import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
DATA_DIR   = os.path.join(BASE_DIR, "data", "raw")
RESULTS_DIR= os.path.join(BASE_DIR, "simulation", "results")

# ── Detection ─────────────────────────────────────────────────────────────────
CONFIDENCE       = 0.4
VEHICLE_CLASS_IDS= {2, 3, 5, 7}
VEHICLE_CLASSES  = {
    'car':        'car',
    'motorcycle': 'boda-boda',
    'bus':        'matatu',
    'truck':      'truck',
    'bicycle':    'bicycle',
}

# ── Signal control ────────────────────────────────────────────────────────────
MIN_GREEN       = 10
MAX_GREEN       = 60
YELLOW_DURATION = 3
MIN_PEDESTRIAN  = 7

# ── Simulation ────────────────────────────────────────────────────────────────
SUMO_HOME   = os.environ.get("SUMO_HOME", "C:/Program Files (x86)/Eclipse/Sumo")
SIM_DURATION= 3600
FIXED_CYCLE = 120