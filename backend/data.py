import random

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, random_split
from torchvision import datasets, transforms

from .config import DATA_DIR, MNIST_DIR, DEFAULT_IMAGE_SIZE, DEFAULT_SEED


def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _split_dataset(dataset, seed: int):
    total = len(dataset)
    train_size = int(0.7 * total)
    val_size = int(0.2 * total)
    test_size = total - train_size - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size, test_size], generator=generator)


def _build_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_mnist_loaders(
    batch_size: int,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
):
    set_seed(seed)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_ds = datasets.MNIST(MNIST_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(MNIST_DIR, train=False, download=True, transform=transform)
    full_ds = ConcatDataset([train_ds, test_ds])
    train_set, val_set, test_set = _split_dataset(full_ds, seed)

    loaders = {
        "train": _build_loader(train_set, batch_size, True, num_workers),
        "val": _build_loader(val_set, batch_size, False, num_workers),
        "test": _build_loader(test_set, batch_size, False, num_workers),
    }

    class_names = [str(i) for i in range(10)]
    normalization = {"mean": (0.1307,), "std": (0.3081,)}
    return loaders, {"train": train_set, "val": val_set, "test": test_set}, class_names, normalization


def get_cats_dogs_loaders(
    batch_size: int,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    data_dir: str = DATA_DIR,
):
    set_seed(seed)
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    train_root = f"{data_dir}/train"
    test_root = f"{data_dir}/test"
    train_ds = datasets.ImageFolder(train_root, transform=transform)
    test_ds = datasets.ImageFolder(test_root, transform=transform)
    full_ds = ConcatDataset([train_ds, test_ds])

    train_set, val_set, test_set = _split_dataset(full_ds, seed)
    loaders = {
        "train": _build_loader(train_set, batch_size, True, num_workers),
        "val": _build_loader(val_set, batch_size, False, num_workers),
        "test": _build_loader(test_set, batch_size, False, num_workers),
    }

    class_names = train_ds.classes
    normalization = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    return loaders, {"train": train_set, "val": val_set, "test": test_set}, class_names, normalization


def denormalize_tensor(tensor, mean, std):
    mean = torch.tensor(mean, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(std, device=tensor.device).view(-1, 1, 1)
    return tensor * std + mean
