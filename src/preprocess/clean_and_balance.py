"""
Module for cleaning and balancing dataset.
- Remove short examples with label 0 (length < 3)
- Handle class imbalance using multiple strategies
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter


# ============================================================
# CLEANING FUNCTIONS
# ============================================================

def clean_short_label_zero_examples(df: pd.DataFrame, min_length: int = 3) -> pd.DataFrame:
    """
    Remove examples with label 0 that have length < min_length.
    
    Args:
        df: DataFrame with 'free_text' and 'label_id' columns
        min_length: Minimum character length for label 0 examples (default: 3)
    
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    # Calculate text length
    df['text_length'] = df['free_text'].str.len()
    
    # Remove short label 0 examples
    before_count = len(df)
    
    # Keep all non-label-0 examples, but filter label 0 by length
    mask = (df['label_id'] != 0) | (df['text_length'] >= min_length)
    df = df[mask].reset_index(drop=True)
    
    removed_count = before_count - len(df)
    
    print(f"[CLEANED] Removed {removed_count} short examples with label 0")
    print(f"[CLEANED] Remaining samples: {len(df):,}")
    
    # Remove temporary column
    df = df.drop('text_length', axis=1)
    
    return df


# ============================================================
# CLASS IMBALANCE FUNCTIONS
# ============================================================

def get_class_distribution(df: pd.DataFrame) -> dict:
    """Get class distribution statistics."""
    label_counts = df['label_id'].value_counts().sort_index()
    total = len(df)
    
    distribution = {}
    for label, count in label_counts.items():
        percentage = (count / total) * 100
        distribution[label] = {
            'count': count,
            'percentage': f"{percentage:.2f}%"
        }
    
    return distribution


def print_class_distribution(df: pd.DataFrame):
    """Print class distribution in a readable format."""
    print("\n[CLASS DISTRIBUTION]")
    distribution = get_class_distribution(df)
    for label, stats in distribution.items():
        print(f"  Label {label}: {stats['count']:,} samples ({stats['percentage']})")


def oversample_minority_classes(df: pd.DataFrame, strategy: str = 'minority') -> pd.DataFrame:
    """
    Oversample minority classes to match majority class.
    
    Args:
        df: DataFrame with 'label_id' column
        strategy: 'minority' = match to max class, 'median' = match to median
    
    Returns:
        Balanced DataFrame
    """
    df = df.copy()
    label_counts = df['label_id'].value_counts()
    
    if strategy == 'minority':
        target_count = label_counts.max()
    elif strategy == 'median':
        target_count = int(label_counts.median())
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    dfs = []
    print("\n[OVERSAMPLING]")
    
    for label in df['label_id'].unique():
        label_df = df[df['label_id'] == label]
        current_count = len(label_df)
        
        if current_count < target_count:
            # Oversample
            oversampled = label_df.sample(
                n=target_count, 
                replace=True, 
                random_state=42
            )
            added = target_count - current_count
            print(f"  Label {label}: {current_count:,} → {target_count:,} (+{added:,})")
        else:
            # Keep as is
            oversampled = label_df
            print(f"  Label {label}: {current_count:,} (unchanged)")
        
        dfs.append(oversampled)
    
    result = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Total samples after oversampling: {len(result):,}")
    
    return result


def undersample_majority_class(df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
    """
    Undersample majority classes to reduce data imbalance.
    
    Args:
        df: DataFrame with 'label_id' column
        strategy: 'median' = match to median, 'minority' = match to min class
    
    Returns:
        Balanced DataFrame
    """
    df = df.copy()
    label_counts = df['label_id'].value_counts()
    
    if strategy == 'median':
        target_count = int(label_counts.median())
    elif strategy == 'minority':
        target_count = label_counts.min()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    dfs = []
    print("\n[UNDERSAMPLING]")
    
    for label in df['label_id'].unique():
        label_df = df[df['label_id'] == label]
        current_count = len(label_df)
        
        if current_count > target_count:
            # Undersample
            undersampled = label_df.sample(
                n=target_count, 
                replace=False, 
                random_state=42
            )
            removed = current_count - target_count
            print(f"  Label {label}: {current_count:,} → {target_count:,} (-{removed:,})")
        else:
            # Keep as is
            undersampled = label_df
            print(f"  Label {label}: {current_count:,} (unchanged)")
        
        dfs.append(undersampled)
    
    result = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Total samples after undersampling: {len(result):,}")
    
    return result


def hybrid_balance(df: pd.DataFrame, target_ratio: float = 0.8) -> pd.DataFrame:
    """
    Hybrid approach: oversample minority AND undersample majority.
    Reduces data loss compared to pure undersampling.
    
    Args:
        df: DataFrame with 'label_id' column
        target_ratio: Target ratio of minority to majority (0.0-1.0)
    
    Returns:
        Balanced DataFrame
    """
    df = df.copy()
    label_counts = df['label_id'].value_counts()
    max_count = label_counts.max()
    min_count = label_counts.min()
    
    # Calculate target count for minority classes
    target_minority = int(max_count * target_ratio)
    target_majority = max_count
    
    dfs = []
    print("\n[HYBRID BALANCING]")
    print(f"  Target ratio: {target_ratio} (minority/majority)")
    
    for label in df['label_id'].unique():
        label_df = df[df['label_id'] == label]
        current_count = len(label_df)
        
        if current_count == max_count:
            # Majority class - keep as is
            result_df = label_df
            print(f"  Label {label} (majority): {current_count:,} (unchanged)")
        else:
            # Minority class - oversample
            result_df = label_df.sample(
                n=target_minority,
                replace=True,
                random_state=42
            )
            added = target_minority - current_count
            print(f"  Label {label} (minority): {current_count:,} → {target_minority:,} (+{added:,})")
        
        dfs.append(result_df)
    
    result = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Total samples after hybrid balancing: {len(result):,}")
    
    return result


def get_class_weights(df: pd.DataFrame) -> dict:
    """
    Calculate class weights for weighted loss functions.
    Useful for training without resampling the data.
    
    Returns:
        Dictionary mapping label_id to weight (higher weight for minority classes)
    """
    label_counts = df['label_id'].value_counts()
    total = len(df)
    
    # Method 1: Inverse frequency
    weights = {}
    for label, count in label_counts.items():
        weights[label] = total / (len(label_counts) * count)
    
    # Normalize to [0.5, 2.0] range
    min_weight = min(weights.values())
    max_weight = max(weights.values())
    
    if max_weight != min_weight:
        weights = {
            k: 0.5 + 1.5 * (v - min_weight) / (max_weight - min_weight)
            for k, v in weights.items()
        }
    
    print("\n[CLASS WEIGHTS]")
    for label, weight in sorted(weights.items()):
        print(f"  Label {label}: {weight:.4f}")
    
    return weights


# ============================================================
# MAIN PIPELINE
# ============================================================

def process_and_balance_dataset(
    input_path: str | Path,
    output_path: str | Path,
    clean_short_examples: bool = True,
    min_length: int = 3,
    balance_strategy: str = 'hybrid',  # 'none', 'oversample', 'undersample', 'hybrid'
    balance_ratio: float = 0.8,
    save_weights: bool = True,
) -> dict:
    """
    Complete pipeline: clean and balance dataset.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to save balanced CSV
        clean_short_examples: Whether to remove short label 0 examples
        min_length: Minimum length for label 0 examples
        balance_strategy: 'none', 'oversample', 'undersample', 'hybrid'
        balance_ratio: Ratio for hybrid balancing
        save_weights: Whether to save class weights to a file
    
    Returns:
        Dictionary with processing statistics
    """
    print("="*60)
    print("DATASET PROCESSING AND BALANCING")
    print("="*60)
    
    # Load dataset
    df = pd.read_csv(input_path)
    print(f"\n[LOADED] Input dataset: {len(df):,} samples")
    
    # Print original distribution
    print("\n[ORIGINAL DISTRIBUTION]")
    print_class_distribution(df)
    
    # Step 1: Clean short examples
    if clean_short_examples:
        df = clean_short_label_zero_examples(df, min_length=min_length)
        print("\n[AFTER CLEANING]")
        print_class_distribution(df)
    
    # Step 2: Balance dataset
    if balance_strategy != 'none':
        if balance_strategy == 'oversample':
            df = oversample_minority_classes(df)
        elif balance_strategy == 'undersample':
            df = undersample_majority_class(df)
        elif balance_strategy == 'hybrid':
            df = hybrid_balance(df, target_ratio=balance_ratio)
        else:
            raise ValueError(f"Unknown balance strategy: {balance_strategy}")
        
        print("\n[AFTER BALANCING]")
        print_class_distribution(df)
    
    # Step 3: Calculate class weights
    weights = get_class_weights(df)
    
    # Save output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[SAVED] Output dataset: {output_path}")
    
    # Save weights
    if save_weights:
        weights_path = output_path.parent / f"{output_path.stem}_weights.json"
        import json
        with open(weights_path, 'w') as f:
            json.dump(weights, f, indent=2)
        print(f"[SAVED] Class weights: {weights_path}")
    
    print("="*60)
    
    return {
        'original_size': len(df),
        'final_size': len(df),
        'weights': weights,
        'distribution': get_class_distribution(df),
    }


if __name__ == "__main__":
    # Example usage
    input_file = Path("../../data/cleaned/train.csv")
    output_file = Path("../../data/balanced/train_balanced.csv")
    
    process_and_balance_dataset(
        input_path=input_file,
        output_path=output_file,
        clean_short_examples=True,
        min_length=3,
        balance_strategy='hybrid',
        balance_ratio=0.8,
        save_weights=True,
    )
