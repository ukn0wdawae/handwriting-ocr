import os
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
import matplotlib.pyplot as plt
import torch
import torchvision
from torchvision.datasets import EMNIST as EMNISTTransposed, MNIST
from torchvision.transforms.v2 import (
    Compose,
    InterpolationMode,
    RandomAffine,
    ToDtype,
    ToImage,
    Transform,
)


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
        operations += [
            RandomAffine(
                degrees=15,
                translate=(0.08, 0.08),
                scale=(0.82, 1.15),
                shear=10,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        ]

    return Compose(operations)


def get_datasets(
    dataset_name: str, data_root: Optional[Path] = None, **kwargs
) -> tuple[EMNIST, EMNIST]:
    """Return training and validation datasets for the named dataset."""
    if data_root is None:
        env_root = os.getenv("DATA_ROOT")
        sandbox_root = Path("/local/sandbox/csci631/datasets/")
        if env_root:
            data_root = Path(env_root)
        elif sandbox_root.exists():
            data_root = sandbox_root
        else:
            data_root = Path(__file__).resolve().parent.parent / ".data_cache"
    else:
        data_root = Path(data_root)

    if not str(data_root).startswith("/local/sandbox"):
        data_root.mkdir(parents=True, exist_ok=True)

    can_download = os.access(data_root, os.W_OK) if data_root.exists() else True
    download = kwargs.pop("download", can_download)

    if dataset_name == "mnist":
        ds_train = MNIST(
            root=data_root / "mnist",
            train=True,
            download=download,
            transform=get_transform(True),
        )
        ds_val = MNIST(
            root=data_root / "mnist",
            train=False,
            download=download,
            transform=get_transform(False),
        )
    elif dataset_name == "emnist":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="byclass",
            download=download,
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="byclass",
            download=download,
            transform=get_transform(False),
        )
    elif dataset_name == "emnist_merged":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="bymerge",
            download=download,
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="bymerge",
            download=download,
            transform=get_transform(False),
        )
    elif dataset_name == "emnist_balanced":
        ds_train = EMNIST(
            root=data_root / "emnist",
            train=True,
            split="balanced",
            download=download,
            transform=get_transform(True),
        )
        ds_val = EMNIST(
            root=data_root / "emnist",
            train=False,
            split="balanced",
            download=download,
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
