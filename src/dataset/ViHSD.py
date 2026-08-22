from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


class ViHSDDataset(Dataset):

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer,
        max_length: int = 128,
    ):
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.df = pd.read_csv(
            self.csv_path
        )
        required_columns = {
            "free_text",
            "label_id",
        }
        missing_columns = (
            required_columns
            - set(self.df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        self.df = self.df.dropna(
            subset=[
                "free_text",
                "label_id",
            ]
        ).reset_index(drop=True)

        self.texts = (
            self.df["free_text"]
            .astype(str)
            .tolist()
        )

        self.labels = (
            self.df["label_id"]
            .astype(int)
            .tolist()
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenization
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # Remove batch dimension
        input_ids = encoding[
            "input_ids"
        ].squeeze(0)

        attention_mask = encoding[
            "attention_mask"
        ].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(
                label,
                dtype=torch.long,
            ),
        }