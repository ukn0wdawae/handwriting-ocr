import datetime
from pathlib import Path
from typing import Optional, Callable

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import trange, tqdm

from datasets import get_datasets
from early_stopping import EarlyStopper
from models import get_model


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)
        correct = (preds == labels).sum()
        return correct / len(labels)


def train_single_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_data: DataLoader,
    loss_fn: Callable,
    step: int,
    device: torch.device,
    writer: Optional[SummaryWriter] = None,
) -> int:
    """Train the model for a single epoch. Returns the updated step count."""
    model.train()
    for im, label in tqdm(train_data, desc="training loop", position=1, leave=False):
        im, label = im.to(device), label.to(device)

        out = model(im)
        loss = loss_fn(out, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if writer is not None:
            writer.add_scalar("loss/train", loss.item(), step)
            writer.add_scalar("acc/train", accuracy(out, label), step)
        step += 1
    return step


def evaluate(
    model: nn.Module,
    val_data: DataLoader,
    criterion: Callable,
    step: int,
    device: torch.device,
    writer: Optional[SummaryWriter] = None,
) -> tuple[float, float]:
    """Evaluate the model on the validation data. Returns the accuracy and loss."""
    model.eval()
    with torch.no_grad():
        total_loss, total_acc = torch.zeros((), device=device), torch.zeros((), device=device)
        total_samples = 0

        for im, label in tqdm(val_data, desc="validation loop", position=1, leave=False):
            im, label = im.to(device), label.to(device)
            out = model(im)
            total_loss += criterion(out, label) * len(label)
            total_acc += accuracy(out, label) * len(label)
            total_samples += len(label)
        val_loss = total_loss / total_samples
        val_acc = total_acc / total_samples
        if writer is not None:
            writer.add_scalar("loss/val", val_loss, step)
            writer.add_scalar("acc/val", val_acc, step)
    return val_acc.item(), val_loss.item()


def train(
    model: nn.Module,
    train_data: Dataset,
    val_data: Dataset,
    num_epochs: int,
    batch_size: int,
    lr: float,
    lr_decay_amt: float,
    lr_decay_every: int,
    stopper_patience: int,
    device: torch.device,
    log_dir: Path,
):
    model.to(device)

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(val_data, batch_size=500, shuffle=False, num_workers=4, pin_memory=True)

    # Initialize the optimizer, loss function, and learning rate scheduler
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    step_size = (
        lr_decay_every if isinstance(lr_decay_every, int) and lr_decay_every > 0 else num_epochs + 1
    )
    scheduler = StepLR(optimizer, step_size=step_size, gamma=lr_decay_amt)
    val_loss_stopper = EarlyStopper(patience=stopper_patience, mode="min")
    start_epoch, step, history = 0, 0, []

    def _save(_file, _ep, _model, _optimizer, _scheduler, _stopper, _history):
        checkpoint = {
            "epoch": _ep,
            "name": _model.__class__.__name__,
            "history": _history,
            "model_state_dict": _model.state_dict(),
            "optimizer_state_dict": _optimizer.state_dict(),
            "scheduler_state_dict": _scheduler.state_dict(),
            "stopper_state_dict": _stopper.state_dict(),
            "classes": train_data.classes,
            "model_slug": model.slug,
        }
        torch.save(checkpoint, _file)

    # Create a SummaryWriter for TensorBoard logging
    writer = SummaryWriter(log_dir / "tensorboard")

    # Load from checkpoint if it exists
    ckpt_latest = log_dir / "checkpoint_latest.pt"
    ckpt_best = log_dir / "checkpoint_best.pt"
    if ckpt_latest.exists():
        checkpoint = torch.load(ckpt_latest, map_location=device, weights_only=False)
        history = checkpoint["history"]
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        val_loss_stopper.load_state_dict(checkpoint["stopper_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        step = start_epoch * len(train_loader)

    for _ep in trange(start_epoch, num_epochs, desc="Training Epochs"):
        # Training loop
        step = train_single_epoch(model, optimizer, train_loader, loss_fn, step, device, writer)

        # Advance the LR scheduler once per epoch after the training loop
        scheduler.step()

        # Evaluate on the validation data
        val_acc, val_loss = evaluate(model, val_loader, loss_fn, step, device, writer)

        # Keep a record of the validation accuracy and loss
        history.append({"val_acc": val_acc, "val_loss": val_loss})
        tqdm.write(
            f"Epoch {_ep + 1}/{num_epochs} - val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
        )

        # Save state to 'best' checkpoint if validation loss is the best so far
        if len(history) == 1 or val_loss <= min(h["val_loss"] for h in history):
            _save(ckpt_best, _ep, model, optimizer, scheduler, val_loss_stopper, history)

        # Save state to 'latest' checkpoint
        _save(ckpt_latest, _ep, model, optimizer, scheduler, val_loss_stopper, history)

        # Check for early stopping
        if val_loss_stopper.update(val_loss):
            print("Early stopping triggered.")
            break

    # Cleanup
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="emnist_balanced")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--device", type=torch.device, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-decay-amt", type=float, default=1.0)
    parser.add_argument("--lr-decay-every", type=int, default=float("inf"))
    parser.add_argument("--stopper-patience", type=int, default=float("inf"))
    args = parser.parse_args()

    if args.device is None:
        args.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    hyperparameter_names = [
        "model",
        "num_epochs",
        "lr",
        "batch_size",
        "lr_decay_amt",
        "lr_decay_every",
        "stopper_patience",
    ]

    train_kwargs = {param: getattr(args, param) for param in hyperparameter_names}
    if not (args.log_dir / "checkpoint_latest.pt").exists():
        run_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.log_dir = args.log_dir / run_name
    args.log_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data = get_datasets(args.dataset)
    train_kwargs["model"] = get_model(args.model, num_classes=len(train_data.classes))

    train(
        **train_kwargs,
        train_data=train_data,
        val_data=val_data,
        device=args.device,
        log_dir=args.log_dir,
    )
