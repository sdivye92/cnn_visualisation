from typing import Callable, Dict, List, Tuple

import torch
from torch import nn

from .config import DEVICE


def _accuracy(logits, targets):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


def train_model(
    model: nn.Module,
    dataloaders: Dict[str, torch.utils.data.DataLoader],
    epochs: int,
    lr: float,
    optimizer_name: str = "adam",
    on_epoch_end: Callable[[int, Dict[str, float]], None] | None = None,
):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        for inputs, targets in dataloaders["train"]:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_acc += _accuracy(logits, targets) * inputs.size(0)

        train_loss /= len(dataloaders["train"].dataset)
        train_acc /= len(dataloaders["train"].dataset)

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for inputs, targets in dataloaders["val"]:
                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                logits = model(inputs)
                loss = criterion(logits, targets)
                val_loss += loss.item() * inputs.size(0)
                val_acc += _accuracy(logits, targets) * inputs.size(0)

        val_loss /= len(dataloaders["val"].dataset)
        val_acc /= len(dataloaders["val"].dataset)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if on_epoch_end:
            on_epoch_end(
                epoch,
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
            )

    return model, history


def extract_layer_weights(model: nn.Module) -> List[Tuple[str, torch.Tensor]]:
    weights = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weights.append((name, module.weight.detach().cpu()))
    return weights
