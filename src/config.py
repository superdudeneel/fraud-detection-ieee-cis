from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]     # project root (Fraud-Detection/)
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"                       # where saved models/results go

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"

CAT_FEATURES = (
    ["ProductCD"] + [f"card{i}" for i in range(1, 7)] + ["addr1", "addr2"]
    + ["P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo"] + [f"id_{i}" for i in range(12, 39)]
)
MISSING_THRESHOLD = 0.90

MODEL_DIR = ROOT / "models"