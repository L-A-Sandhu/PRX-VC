from pathlib import Path
PROCESS_DATA_DIR=Path(__file__).resolve().parents[1]/"data"
TARGET_COL="Load_Demand_MW"
SPLITS=["train","val","test"]
