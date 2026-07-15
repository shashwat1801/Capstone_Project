from pathlib import Path

# Root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA = ROOT_DIR / "data" / "raw" / "RTA Dataset.csv"
PROCESSED_DATA = ROOT_DIR / "data" / "processed" / "roadsafetydata_final_ml_ready.csv"

# Output folders
MODEL_DIR = ROOT_DIR / "models"
PLOT_DIR = ROOT_DIR / "outputs" / "plots"
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

# Create folders if they don't exist
MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Random seed
RANDOM_STATE = 42

# Test split
TEST_SIZE = 0.20

# Target column
TARGET_COLUMN = "Accident_severity"
