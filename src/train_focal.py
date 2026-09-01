from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from src.models.PhoBERT import PhoBERTClassifier
from src.models.tokenizer import load_tokenizer
from src.dataset.data_loader import create_dataloader


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DEVICE
# ============================================================

def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Move all tensors in a batch to the selected device.
    """

    return {
        key: value.to(device)
        for key, value in batch.items()
    }


# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection"
    https://arxiv.org/abs/1708.02002
    
    FL(pt) = -α_t * (1 - pt)^γ * log(pt)
    
    where:
        - α_t: weight for class t (inverse-frequency weights)
        - γ: focusing parameter (default 2.0)
        - pt: probability of the correct class
    
    Args:
        weight: Tensor of shape (num_classes,) with weights for each class
        alpha: Weighting factor in [0, 1] to balance positive vs negative examples
               or a list of weights for each class (default: use weight)
        gamma: Exponent of the modulating factor (1 - pt)^gamma to 
               balance easy vs hard examples (default: 2.0)
        reduction: Specifies the reduction to apply to the output
                   ('none' | 'mean' | 'sum', default: 'mean')
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super(FocalLoss, self).__init__()

        self.weight = weight
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

        if reduction not in ("none", "mean", "sum"):
            raise ValueError(
                f"Invalid reduction mode: {reduction}"
            )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: Tensor of shape (batch_size, num_classes)
            targets: Tensor of shape (batch_size,) with class indices
        
        Returns:
            Focal loss value
        """

        # Get probabilities
        p = torch.softmax(logits, dim=-1)

        # Get class probabilities
        ce_loss = torch.nn.functional.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
        )

        # Get the probability of the true class
        p_t = p.gather(1, targets.view(-1, 1)).squeeze(1)

        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma

        # Compute focal loss
        focal_loss = focal_weight * ce_loss

        # Apply alpha if provided
        if self.alpha is not None:

            if isinstance(self.alpha, (float, int)):

                alpha_t = torch.tensor(
                    self.alpha,
                    dtype=focal_loss.dtype,
                    device=focal_loss.device,
                )

            else:

                alpha_t = self.alpha.gather(
                    0,
                    targets,
                )

            focal_loss = alpha_t * focal_loss

        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()

        elif self.reduction == "sum":
            return focal_loss.sum()

        else:
            return focal_loss


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
    num_labels: int,
) -> dict[str, float]:
    """
    Calculate classification metrics.

    Returns:
        accuracy
        macro precision
        macro recall
        macro F1
        F1 for each class
    """

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_labels)),
        average=None,
        zero_division=0,
    )

    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    for label_id in range(num_labels):

        metrics[f"precision_{label_id}"] = float(
            precision[label_id]
        )

        metrics[f"recall_{label_id}"] = float(
            recall[label_id]
        )

        metrics[f"f1_{label_id}"] = float(
            f1[label_id]
        )

    return metrics


def compute_class_weights(
    train_path: str | Path,
    num_labels: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute inverse-frequency weights for imbalanced classification.
    Larger weight is assigned to minority classes to reduce bias.
    """

    train_df = pd.read_csv(train_path)

    if "label_id" not in train_df.columns:
        raise ValueError(
            "Training data must contain a 'label_id' column."
        )

    counts = (
        train_df["label_id"]
        .astype(int)
        .value_counts()
        .reindex(
            range(num_labels),
            fill_value=0,
        )
        .astype(np.float32)
    )

    # inverse-frequency weights normalized around 1.0
    weights = (
        counts.sum() / (num_labels * counts)
    )
    weights = weights.replace([np.inf, -np.inf], 0.0)
    weights = weights.fillna(0.0).to_numpy(dtype=np.float32)

    if np.allclose(weights, 0.0):
        return torch.ones(
            num_labels,
            dtype=torch.float32,
            device=device,
        )

    weights = weights / weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> float:
    """
    Train model for one epoch.

    Returns:
        Average training loss.
    """

    model.train()

    total_loss = 0.0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        desc="Training",
        leave=True,
        dynamic_ncols=True,
        bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    )

    for batch in progress_bar:

        batch = move_batch_to_device(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # FORWARD + BACKWARD
        # ----------------------------------------------------

        if use_amp:

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
            ):

                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )

                loss = criterion(
                    logits,
                    batch["labels"],
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

        else:

            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )

            loss = criterion(
                logits,
                batch["labels"],
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

        # ----------------------------------------------------
        # SCHEDULER
        # ----------------------------------------------------

        scheduler.step()

        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        batch_size = batch["labels"].size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        # ----------------------------------------------------
        # PROGRESS BAR
        # ----------------------------------------------------

    return total_loss / total_samples


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_labels: int,
) -> tuple[float, dict[str, float]]:
    """
    Validate model.

    Returns:
        validation loss
        validation metrics
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    progress_bar = tqdm(
        loader,
        desc="Validation",
        leave=True,
        dynamic_ncols=True,
        bar_format="{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    )

    for batch in progress_bar:

        batch = move_batch_to_device(
            batch,
            device,
        )

        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        loss = criterion(
            logits,
            batch["labels"],
        )

        batch_size = batch["labels"].size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        # ----------------------------------------------------
        # PREDICTIONS
        # ----------------------------------------------------

        predictions = torch.argmax(
            logits,
            dim=-1,
        )

        labels = batch["labels"]

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

    val_loss = total_loss / total_samples

    metrics = calculate_metrics(
        y_true=all_labels,
        y_pred=all_predictions,
        num_labels=num_labels,
    )

    return (
        val_loss,
        metrics,
    )


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_macro_f1: float,
    patience_counter: int,
    config: dict,
) -> None:
    """
    Save complete training state.

    Checkpoint contains:
        - model
        - optimizer
        - scheduler
        - AMP scaler
        - epoch
        - best Macro-F1
        - patience counter
        - training config
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": epoch,

        "model_state_dict": (
            model.state_dict()
        ),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

        "scaler_state_dict": (
            scaler.state_dict()
        ),

        "best_macro_f1": best_macro_f1,

        "patience_counter": patience_counter,

        "config": config,
    }

    torch.save(
        checkpoint,
        path,
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, float, int]:
    """
    Load complete training state.

    Returns:
        start_epoch
        best_macro_f1
        patience_counter
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    print()
    print("=" * 80)
    print("RESUMING TRAINING")
    print("=" * 80)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    epoch = int(
        checkpoint["epoch"]
    )

    best_macro_f1 = float(
        checkpoint.get(
            "best_macro_f1",
            -float("inf"),
        )
    )

    patience_counter = int(
        checkpoint.get(
            "patience_counter",
            0,
        )
    )

    print(
        f"Checkpoint       : {path}"
    )

    print(
        f"Last epoch       : {epoch}"
    )

    print(
        f"Best Macro-F1    : "
        f"{best_macro_f1:.4f}"
    )

    return (
        epoch + 1,
        best_macro_f1,
        patience_counter,
    )


# ============================================================
# SAVE METRICS CSV
# ============================================================

def save_metrics_csv(
    history: list[dict],
    path: Path,
) -> None:
    """
    Save accumulated training history.

    The same CSV is overwritten after every epoch,
    so it always contains the latest training history.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(history)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train(
    model_name: str,
    train_path: str,
    val_path: str,
    checkpoint_dir: str | Path,
    num_labels: int,
    max_length: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    dropout: float,
    patience: int,
    checkpoint_interval: int,
    num_workers: int,
    use_amp: bool,
    resume_path: Optional[str],
    device: str,
    label_names: dict[int, str],
    seed: int = 42,
    focal_gamma: float = 2.0,
) -> None:
    """
    Train PhoBERT with Focal Loss for class imbalance.
    
    Args:
        focal_gamma: Focusing parameter for Focal Loss (default: 2.0)
                     Higher values (e.g., 2.0-5.0) put more focus on hard examples
    """

    # ========================================================
    # SETUP
    # ========================================================

    set_seed(seed)

    checkpoint_dir = Path(
        checkpoint_dir
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        device == "cuda"
        and not torch.cuda.is_available()
    ):
        print(
            "[WARNING] CUDA requested "
            "but is not available."
        )

        device = "cpu"

    torch_device = torch.device(
        device
    )

    # AMP only makes sense on CUDA.
    use_amp = (
        use_amp
        and torch_device.type == "cuda"
    )

    # ========================================================
    # CONFIG
    # ========================================================

    config = {
        "model_name": model_name,
        "train_path": train_path,
        "val_path": val_path,
        "num_labels": num_labels,
        "max_length": max_length,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "patience": patience,
        "checkpoint_interval": checkpoint_interval,
        "num_workers": num_workers,
        "use_amp": use_amp,
        "device": str(torch_device),
        "label_names": label_names,
        "seed": seed,
        "loss_function": "FocalLoss",
        "focal_gamma": focal_gamma,
    }

    print()
    print("=" * 80)
    print("TRAINING CONFIGURATION (FOCAL LOSS)")
    print("=" * 80)
    print(f"Device: {torch_device} | Batch: {batch_size} | Epochs: {epochs} | LR: {learning_rate}")
    print(f"Loss: Focal Loss (γ={focal_gamma}) | AMP: {use_amp} | Checkpoint: {checkpoint_dir}")

    # ========================================================
    # TOKENIZER
    # ========================================================

    print("Loading tokenizer...")
    tokenizer = load_tokenizer(
        model_name
    )
    print("✓ Tokenizer loaded")

    # ========================================================
    # DATALOADERS
    # ========================================================

    print("Loading dataset...")
    train_loader = create_dataloader(
        csv_path=train_path,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = create_dataloader(
        csv_path=val_path,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        shuffle=False,
        num_workers=num_workers,
    )

    print(
        f"✓ Train: {len(train_loader.dataset):,} samples ({len(train_loader)} batches) | "
        f"Val: {len(val_loader.dataset):,} samples ({len(val_loader)} batches)"
    )

    # ========================================================
    # MODEL
    # ========================================================

    print("Loading PhoBERT...")
    model = PhoBERTClassifier(
        model_name=model_name,
        num_labels=num_labels,
        dropout=dropout,
    )
    model.to(torch_device)
    print("✓ Model loaded")

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    total_training_steps = (
        len(train_loader) * epochs
    )

    warmup_steps = int(
        0.1 * total_training_steps
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    # ========================================================
    # FOCAL LOSS
    # ========================================================

    class_weights = compute_class_weights(
        train_path=train_path,
        num_labels=num_labels,
        device=torch_device,
    )

    criterion = FocalLoss(
        weight=class_weights,
        alpha=None,  # Use weight parameter instead
        gamma=focal_gamma,
        reduction="mean",
    )

    print(f"Class weights: {[f'{w:.2f}' for w in class_weights.cpu().tolist()]} | Focal γ: {focal_gamma}")

    # ========================================================
    # AMP
    # ========================================================

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    # ========================================================
    # RESUME
    # ========================================================

    start_epoch = 1

    best_macro_f1 = -float("inf")

    patience_counter = 0

    history = []

    metrics_path = (
        checkpoint_dir / "metrics.csv"
    )

    if resume_path is not None:

        (
            start_epoch,
            best_macro_f1,
            patience_counter,
        ) = load_checkpoint(
            path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=torch_device,
        )

        # ----------------------------------------------------
        # LOAD PREVIOUS METRICS
        # ----------------------------------------------------

        if metrics_path.exists():
            history_df = pd.read_csv(
                metrics_path
            )
            history = (
                history_df
                .to_dict("records")
            )
            print(f"✓ Resumed from epoch {start_epoch} | Previous history: {len(history)} epochs")

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    print()
    print("=" * 80)
    print("START TRAINING (FOCAL LOSS)")
    print("=" * 80)
    print()

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):
        print(f"\nEpoch {epoch}/{epochs}")
        print("-" * 80)

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=torch_device,
            scaler=scaler,
            use_amp=use_amp,
        )

        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        (
            val_loss,
            val_metrics,
        ) = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=torch_device,
            num_labels=num_labels,
        )

        macro_f1 = val_metrics[
            "macro_f1"
        ]

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(f"Loss - Train: {train_loss:.4f} | Val: {val_loss:.4f}")
        print(f"Accuracy: {val_metrics['accuracy']:.4f} | Macro-F1: {macro_f1:.4f}")
        
        f1_scores = [f"{label_names[i]}: {val_metrics[f'f1_{i}']:.4f}" for i in range(len(label_names))]
        print(f"F1 per class - {' | '.join(f1_scores)}")

        # ----------------------------------------------------
        # METRICS HISTORY
        # ----------------------------------------------------

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics,
        }

        history.append(
            epoch_metrics
        )

        # ----------------------------------------------------
        # UPDATE SINGLE CSV
        # ----------------------------------------------------

        save_metrics_csv(
            history=history,
            path=metrics_path,
        )

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        is_best = (
            macro_f1 > best_macro_f1
        )

        if is_best:

            best_macro_f1 = macro_f1

            patience_counter = 0

            best_path = (
                checkpoint_dir
                / "best.pth"
            )

            torch.save(
                {
                    "epoch": epoch,

                    "model_state_dict": (
                        model.state_dict()
                    ),

                    "best_macro_f1": (
                        best_macro_f1
                    ),

                    "config": config,
                },
                best_path,
            )

            print(f"✓ [BEST] Macro-F1 improved to {best_macro_f1:.4f}")

        else:
            patience_counter += 1
            print(f"  No improvement (Patience: {patience_counter}/{patience})")

        # ----------------------------------------------------
        # SAVE EPOCH CHECKPOINT
        # ----------------------------------------------------

        if (
            epoch % checkpoint_interval == 0
        ):

            epoch_path = (
                checkpoint_dir
                / f"epoch_{epoch:02d}.pth"
            )
            save_checkpoint(
                path=epoch_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_macro_f1=best_macro_f1,
                patience_counter=patience_counter,
                config=config,
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if patience_counter >= patience:
            print()
            print("=" * 80)
            print(f"EARLY STOPPING - No improvement for {patience} epochs")
            print("=" * 80)
            break

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best Macro-F1: {best_macro_f1:.4f}")
    print(f"Results saved to: {checkpoint_dir}")
