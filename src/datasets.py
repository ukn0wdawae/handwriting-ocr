import os
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
import matplotlib.pyplot as plt
import torch
import torchvision
from torchvision.datasets import EMNIST as EMNISTTransposed, MNIST
from torchvision.transforms.v2 import Transform, ToImage, ToDtype, RandomRotation, Compose


class EMNIST(EMNISTTransposed):
    """Torchvision's copy of EMNIST seems to have a strange bug where the spatial axes are
    transposed, though this is not the case for MNIST. This class fixes it during __getitem__ so
    no additional transforms are needed to fix it.

    Also, we can't do the reasonable thing of importing 'EMNIST' and then naming this class
    EMNIST, since internally some parent classes use __class__.__name__ to
    create paths. So we're left matching the original class name while fixing the behavior.
    """
    def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
        img, label = super().__getitem__(idx)
        return img.transpose(-1, -2), label


def get_transform(train: bool) -> Callable:
    """Return a transform. When train is True, include data augmentation. When train is False,
    only include normalization.
    """
    operations: list[Transform] = [ToImage(), ToDtype(torch.float32, scale=True)]

    if train:
        operations += [RandomRotation(15)]

    return Compose(operations)


def get_datasets(
    dataset_name: str, data_root: Optional[Path] = None, **kwargs
) -> tuple[EMNIST, EMNIST]:
    """Return training and validation datasets for the named dataset."""
    if data_root is None:
        data_root = Path(os.getenv("DATA_ROOT", "/local/sandbox/csci631/datasets/"))
    if dataset_name == "mnist":
        ds_train = MNIST(root=data_root / "mnist", train=True, transform=get_transform(True))
        ds_val = MNIST(root=data_root / "mnist", train=False, transform=get_transform(False))
    elif dataset_name == "emnist":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="byclass",
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="byclass",
            transform=get_transform(False),
        )
    elif dataset_name == "emnist_merged":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="bymerge",
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="bymerge",
            transform=get_transform(False),
        )
    elif dataset_name == "emnist_balanced":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="balanced",
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="balanced",
            transform=get_transform(False),
        )
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")
    return ds_train, ds_val


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="emnist_balanced")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    ds_train, ds_val = get_datasets(args.dataset)
    dl = torch.utils.data.DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    examples = next(iter(dl))[0]
    print(examples.shape)
    grid = torchvision.utils.make_grid(examples, nrow=8)
    display = grid.numpy().transpose(1, 2, 0)

    plt.imshow(display)
    plt.title("Samples from training data")
    plt.show()

    dl = torch.utils.data.DataLoader(ds_val, batch_size=args.batch_size, shuffle=True)
    examples = next(iter(dl))[0]
    print(examples.shape)
    grid = torchvision.utils.make_grid(examples, nrow=8)
    display = grid.numpy().transpose(1, 2, 0)

    plt.imshow(display)
    plt.title("Samples from validation data")
    plt.show()
