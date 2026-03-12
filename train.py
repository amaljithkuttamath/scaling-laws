"""Training loop for transformer language models on TinyStories."""

import math
import torch
import torch.nn.functional as F
import tiktoken
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tqdm import tqdm

from model import TransformerLM


class TokenDataset(Dataset):
    """Pre-tokenized dataset stored as a flat token buffer."""

    def __init__(self, tokens: list[int], seq_len: int):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.seq_len = seq_len
        # Drop the last incomplete chunk
        n_complete = (len(self.tokens) - 1) // seq_len
        self.tokens = self.tokens[: n_complete * seq_len + 1]

    def __len__(self) -> int:
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        x = self.tokens[start : start + self.seq_len]
        y = self.tokens[start + 1 : start + self.seq_len + 1]
        return x, y


def prepare_data(
    max_tokens: int, seq_len: int = 256, split: str = "train"
) -> TokenDataset:
    """Load TinyStories and tokenize up to max_tokens."""
    enc = tiktoken.get_encoding("cl100k_base")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    tokens: list[int] = []
    for example in ds:
        tokens.extend(enc.encode(example["text"]))
        if len(tokens) >= max_tokens:
            tokens = tokens[:max_tokens]
            break
    return TokenDataset(tokens, seq_len)


def train_model(
    model: TransformerLM,
    train_tokens: int,
    device: str = "cpu",
    seq_len: int = 256,
    batch_size: int = 32,
    lr: float = 3e-4,
    warmup_steps: int = 100,
    val_tokens: int | None = None,
) -> dict:
    """Train a model and return metrics.

    Returns dict with keys: final_train_loss, final_val_loss, loss_trajectory.
    """
    if val_tokens is None:
        val_tokens = max(train_tokens // 10, seq_len * 4)

    model = model.to(device)

    # Prepare data
    print(f"  Loading training data ({train_tokens} tokens)...")
    train_ds = prepare_data(train_tokens, seq_len, split="train")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    print(f"  Loading validation data ({val_tokens} tokens)...")
    val_ds = prepare_data(val_tokens, seq_len, split="validation")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    total_steps = len(train_loader)

    def lr_schedule(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    # Training
    loss_trajectory: list[float] = []
    model.train()
    pbar = tqdm(train_loader, desc="  Training", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        loss_trajectory.append(loss.item())
        pbar.set_postfix(loss=f"{loss.item():.3f}")

    # Validation
    model.eval()
    val_losses: list[float] = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            val_losses.append(loss.item())

    final_val = sum(val_losses) / len(val_losses) if val_losses else float("nan")
    final_train = sum(loss_trajectory[-10:]) / min(10, len(loss_trajectory))

    return {
        "final_train_loss": final_train,
        "final_val_loss": final_val,
        "loss_trajectory": loss_trajectory,
    }
