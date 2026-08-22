import torch.nn as nn
from transformers import AutoModel

DEFAULT_MODEL_NAME = "vinai/phobert-base"

class PhoBERTClassifier(nn.Module):

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        num_labels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Pretrained PhoBERT backbone
        self.phobert = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.phobert.config.hidden_size

        # Classification head
        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_size,
            num_labels,
        )

    def forward(
        self,
        input_ids,
        attention_mask,
    ):
        outputs = self.phobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # First token representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        cls_output = self.dropout(
            cls_output
        )

        logits = self.classifier(
            cls_output
        )

        return logits