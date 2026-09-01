# run_focal.py

from pathlib import Path
import torch

from src.train_focal import train


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "vinai/phobert-base"

TRAIN_PATH = "data/cleaned/train.csv"
VAL_PATH = "data/cleaned/val.csv"

CHECKPOINT_DIR = Path("checkpoints_focal")

NUM_LABELS = 3
MAX_LENGTH = 128

BATCH_SIZE = 32
EPOCHS = 15

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

DROPOUT = 0.1

PATIENCE = 5

CHECKPOINT_INTERVAL = 5

NUM_WORKERS = 4

USE_AMP = True

RESUME_PATH = None
# Ví dụ:
# RESUME_PATH = "checkpoints_focal/epoch_03/checkpoint.pt"

# ============================================================
# FOCAL LOSS CONFIGURATION
# ============================================================

# Focusing parameter for Focal Loss
# γ (gamma) controls how much to down-weight easy examples
# Higher values (2.0-5.0) put more focus on hard examples
FOCAL_GAMMA = 2.0


LABEL_NAMES = {
    0: "CLEAN",
    1: "OFFENSIVE",
    2: "HATE",
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print("=" * 80)
    print("PhoBERT ViHSD TRAINING (FOCAL LOSS)")
    print("=" * 80)

    print(f"Device          : {DEVICE}")
    print(f"Batch size      : {BATCH_SIZE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Max length      : {MAX_LENGTH}")
    print(f"Learning rate   : {LEARNING_RATE}")
    print(f"AMP             : {USE_AMP}")
    print(f"Focal gamma     : {FOCAL_GAMMA}")

    train(
        model_name=MODEL_NAME,
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        checkpoint_dir=CHECKPOINT_DIR,
        num_labels=NUM_LABELS,
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        dropout=DROPOUT,
        patience=PATIENCE,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        num_workers=NUM_WORKERS,
        use_amp=USE_AMP,
        resume_path=RESUME_PATH,
        device=DEVICE,
        label_names=LABEL_NAMES,
        focal_gamma=FOCAL_GAMMA,
    )
