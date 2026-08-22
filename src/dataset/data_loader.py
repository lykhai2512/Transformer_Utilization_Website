from torch.utils.data import DataLoader

from .ViHSD import ViHSDDataset


def create_dataloader(
    csv_path,
    tokenizer,
    batch_size=16,
    max_length=128,
    shuffle=False,
    num_workers=0,
):
    dataset = ViHSDDataset(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    return loader