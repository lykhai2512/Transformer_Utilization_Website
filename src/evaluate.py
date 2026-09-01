from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.models.PhoBERT import PhoBERTClassifier
from src.models.tokenizer import load_tokenizer
from src.dataset.data_loader import create_dataloader


# ============================================================
# DEVICE
# ============================================================

def get_device(
    device: str,
) -> torch.device:
    """
    Get available device.
    """

    if (
        device == "cuda"
        and not torch.cuda.is_available()
    ):
        print(
            "[WARNING] CUDA requested "
            "but is not available."
        )

        device = "cpu"

    return torch.device(device)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_model(
    checkpoint_path: str | Path,
    model_name: str,
    num_labels: int,
    dropout: float,
    device: torch.device,
):
    """
    Load model weights from checkpoint.
    """

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    print()
    print("=" * 80)
    print("LOADING CHECKPOINT")
    print("=" * 80)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    # --------------------------------------------------------
    # Load config if available
    # --------------------------------------------------------

    checkpoint_config = checkpoint.get(
        "config",
        {},
    )

    model_name = checkpoint_config.get(
        "model_name",
        model_name,
    )

    num_labels = checkpoint_config.get(
        "num_labels",
        num_labels,
    )

    dropout = checkpoint_config.get(
        "dropout",
        dropout,
    )

    label_names = checkpoint_config.get(
        "label_names",
        {},
    )

    # JSON/PyTorch may store dict keys as strings.
    label_names = {
        int(key): value
        for key, value in label_names.items()
    }

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = PhoBERTClassifier(
        model_name=model_name,
        num_labels=num_labels,
        dropout=dropout,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print(
        f"Checkpoint : {checkpoint_path}"
    )

    print(
        f"Model      : {model_name}"
    )

    print(
        f"Num labels : {num_labels}"
    )

    if "epoch" in checkpoint:
        print(
            f"Epoch      : "
            f"{checkpoint['epoch']}"
        )

    if "best_macro_f1" in checkpoint:
        print(
            f"Best F1    : "
            f"{checkpoint['best_macro_f1']:.4f}"
        )

    return (
        model,
        checkpoint_config,
        label_names,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_labels: int,
    label_names: dict[int, str],
):
    """
    Evaluate model on test set.

    Returns:
        metrics
        predictions dataframe
        confusion matrix
    """

    model.eval()

    all_labels = []
    all_predictions = []
    all_confidences = []
    all_texts = []

    progress_bar = tqdm(
        loader,
        desc="Testing",
        dynamic_ncols=True,
    )

    for batch in progress_bar:

        # ----------------------------------------------------
        # MOVE TO DEVICE
        # ----------------------------------------------------

        labels = batch["labels"]

        batch_device = {
            key: value.to(device)
            for key, value in batch.items()
            if torch.is_tensor(value)
        }

        # ----------------------------------------------------
        # FORWARD
        # ----------------------------------------------------

        logits = model(
            input_ids=batch_device["input_ids"],
            attention_mask=batch_device["attention_mask"],
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        confidence, predictions = torch.max(
            probabilities,
            dim=-1,
        )

        # ----------------------------------------------------
        # COLLECT
        # ----------------------------------------------------

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_confidences.extend(
            confidence.cpu().tolist()
        )

        if "text" in batch:

            all_texts.extend(
                batch["text"]
            )

        else:

            all_texts.extend(
                [""] * labels.size(0)
            )

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        progress_bar.set_postfix(
            samples=len(all_labels)
        )

    # ========================================================
    # METRICS
    # ========================================================

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=list(range(num_labels)),
            average=None,
            zero_division=0,
        )
    )

    macro_precision = float(
        np.mean(precision)
    )

    macro_recall = float(
        np.mean(recall)
    )

    macro_f1 = float(
        np.mean(f1)
    )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    for label_id in range(num_labels):

        metrics[
            f"precision_{label_id}"
        ] = float(
            precision[label_id]
        )

        metrics[
            f"recall_{label_id}"
        ] = float(
            recall[label_id]
        )

        metrics[
            f"f1_{label_id}"
        ] = float(
            f1[label_id]
        )

        metrics[
            f"support_{label_id}"
        ] = int(
            support[label_id]
        )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(num_labels)),
    )

    # ========================================================
    # PREDICTION DATAFRAME
    # ========================================================

    prediction_data = []

    for (
        text,
        true_label,
        pred_label,
        confidence,
    ) in zip(
        all_texts,
        all_labels,
        all_predictions,
        all_confidences,
    ):

        prediction_data.append(
            {
                "text": text,
                "true_label_id": true_label,
                "true_label": label_names.get(
                    true_label,
                    str(true_label),
                ),
                "predicted_label_id": pred_label,
                "predicted_label": label_names.get(
                    pred_label,
                    str(pred_label),
                ),
                "confidence": confidence,
                "correct": (
                    true_label == pred_label
                ),
            }
        )

    predictions_df = pd.DataFrame(
        prediction_data
    )

    return (
        metrics,
        predictions_df,
        cm,
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    metrics: dict[str, float],
    label_names: dict[int, str],
    confusion: np.ndarray,
) -> None:
    """
    Print evaluation results.
    """

    print()
    print("=" * 80)
    print("TEST RESULTS")
    print("=" * 80)

    print(
        f"Accuracy        : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision : "
        f"{metrics['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall    : "
        f"{metrics['macro_recall']:.4f}"
    )

    print(
        f"Macro F1        : "
        f"{metrics['macro_f1']:.4f}"
    )

    print()
    print("-" * 80)
    print("PER-CLASS RESULTS")
    print("-" * 80)

    for label_id, label_name in label_names.items():

        print()
        print(
            f"Class {label_id}: {label_name}"
        )

        print(
            f"  Precision : "
            f"{metrics[f'precision_{label_id}']:.4f}"
        )

        print(
            f"  Recall    : "
            f"{metrics[f'recall_{label_id}']:.4f}"
        )

        print(
            f"  F1        : "
            f"{metrics[f'f1_{label_id}']:.4f}"
        )

        print(
            f"  Support   : "
            f"{metrics[f'support_{label_id}']}"
        )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    print()
    print("-" * 80)
    print("CONFUSION MATRIX")
    print("-" * 80)

    print(confusion)

    print()
    print(
        "Rows = True labels"
    )

    print(
        "Columns = Predicted labels"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # CONFIG
    # ========================================================

    MODEL_NAME = (
        "vinai/phobert-base"
    )

    TEST_PATH = (
        "data/cleaned/test.csv"
    )

    CHECKPOINT_PATH = (
        "checkpoints/best.pth"
    )

    OUTPUT_DIR = Path(
        "evaluation"
    )

    OUTPUT_PREDICTIONS = (
        OUTPUT_DIR
        / "test_predictions.csv"
    )

    OUTPUT_METRICS = (
        OUTPUT_DIR
        / "test_metrics.csv"
    )

    NUM_LABELS = 3

    MAX_LENGTH = 128

    BATCH_SIZE = 32

    DROPOUT = 0.1

    NUM_WORKERS = 2

    DEVICE = "cuda"

    LABEL_NAMES = {
        0: "NONE",
        1: "TOXIC",
        2: "OTHER",
    }

    # ========================================================
    # DEVICE
    # ========================================================

    device = get_device(
        DEVICE
    )

    print()
    print("=" * 80)
    print("PHOBERT TEST EVALUATION")
    print("=" * 80)

    print(
        f"Device     : {device}"
    )

    print(
        f"Checkpoint : {CHECKPOINT_PATH}"
    )

    print(
        f"Test set   : {TEST_PATH}"
    )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print()
    print("=" * 80)
    print("LOADING TOKENIZER")
    print("=" * 80)

    tokenizer = load_tokenizer(
        MODEL_NAME
    )

    print(
        "Tokenizer loaded successfully."
    )

    # ========================================================
    # TEST DATALOADER
    # ========================================================

    print()
    print("=" * 80)
    print("LOADING TEST DATASET")
    print("=" * 80)

    test_loader = create_dataloader(
        csv_path=TEST_PATH,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print(
        f"Test samples : "
        f"{len(test_loader.dataset):,}"
    )

    print(
        f"Test batches : "
        f"{len(test_loader):,}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    (
        model,
        checkpoint_config,
        checkpoint_label_names,
    ) = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        model_name=MODEL_NAME,
        num_labels=NUM_LABELS,
        dropout=DROPOUT,
        device=device,
    )

    # Use label names stored in checkpoint
    # if they exist.
    if checkpoint_label_names:

        LABEL_NAMES = (
            checkpoint_label_names
        )

    # Use max_length from checkpoint
    # if available.
    if "max_length" in checkpoint_config:

        MAX_LENGTH = int(
            checkpoint_config[
                "max_length"
            ]
        )

    # ========================================================
    # EVALUATE
    # ========================================================

    (
        metrics,
        predictions_df,
        confusion,
    ) = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        num_labels=NUM_LABELS,
        label_names=LABEL_NAMES,
    )

    # ========================================================
    # PRINT
    # ========================================================

    print_results(
        metrics=metrics,
        label_names=LABEL_NAMES,
        confusion=confusion,
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions_df.to_csv(
        OUTPUT_PREDICTIONS,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics_row = {
        "checkpoint": CHECKPOINT_PATH,
        "test_samples": len(
            predictions_df
        ),
        **metrics,
    }

    pd.DataFrame(
        [metrics_row]
    ).to_csv(
        OUTPUT_METRICS,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("=" * 80)
    print("EVALUATION FINISHED")
    print("=" * 80)

    print(
        f"Predictions : "
        f"{OUTPUT_PREDICTIONS}"
    )

    print(
        f"Metrics     : "
        f"{OUTPUT_METRICS}"
    )


if __name__ == "__main__":
    main()