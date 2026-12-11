"""Paths and constants shared by training and the Streamlit app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DEMO_DIR = ROOT / "data" / "demo"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "best_model.joblib"

RANDOM_STATE = 42
TARGET = "isFraud"
