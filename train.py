"""
train.py
Training script for the Character-Level RNN Language Model.
Uses teacher forcing: the true previous character is fed as input at each step.

CS5760 - Natural Language Processing | Homework 4
Student: Sai Charan Reddy Chitla | ID: 700773711
University of Central Missouri
"""

import os
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from char_rnn import CharRNN, CharDataset, build_vocab


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
SEQ_LEN      = 75       # Length of each training sequence
BATCH_SIZE   = 64       # Number of sequences per batch
EMBED_SIZE   = 64       # Character embedding dimension
HIDDEN_SIZE  = 128      # LSTM hidden state size
NUM_LAYERS   = 2        # Stacked LSTM layers
DROPOUT      = 0.3      # Dropout probability
EPOCHS       = 10       # Training epochs
LR           = 0.001    # Adam learning rate
VAL_SPLIT    = 0.1      # Fraction of data used for validation
SAVE_PATH    = "model_checkpoint.pt"  # Where to save the trained model


def load_corpus():
    """
    Load the training corpus.
    Uses a built-in toy corpus if data/corpus.txt is not found.
    """
    corpus_path = os.path.join("data", "corpus.txt")
    if os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"Loaded corpus from '{corpus_path}' ({len(text):,} characters)")
    else:
        # Toy corpus: repeated short phrases to bootstrap training
        text = (
            "hello world hello help me hello world helper "
            "the quick brown fox jumps over the lazy dog "
            "to be or not to be that is the question "
            "all that glitters is not gold "
            "in the beginning was the word "
            "it was the best of times it was the worst of times "
            "call me ishmael some years ago never mind how long "
            "it is a truth universally acknowledged "
            "happy families are all alike every unhappy family "
            "the sky above the port was the color of television "
        ) * 80   # Repeat to create a reasonably-sized dataset
        print(f"Using toy corpus ({len(text):,} characters). "
              f"Place a plain-text file at data/corpus.txt for better results.")
    return text


def train():
    # ── Device setup ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Load data ─────────────────────────────────────────────────────────────
    text = load_corpus()
    chars, char2idx, idx2char = build_vocab(text)
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size} unique characters")

    # Save vocab for generation
    torch.save({"char2idx": char2idx, "idx2char": idx2char}, "vocab.pt")

    # ── Dataset and DataLoader ─────────────────────────────────────────────────
    full_dataset = CharDataset(text, char2idx, seq_len=SEQ_LEN)
    val_size     = max(1, int(len(full_dataset) * VAL_SPLIT))
    train_size   = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Model, loss, optimizer ─────────────────────────────────────────────────
    model     = CharRNN(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()    # Combines log-softmax + NLL loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Training loop ──────────────────────────────────────────────────────────
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        # ── Train phase ───────────────────────────────────────────────────────
        model.train()
        total_train_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs  = inputs.to(device)   # (batch, seq_len)
            targets = targets.to(device)  # (batch, seq_len)

            # Initialize hidden state fresh each batch (truncated BPTT)
            hidden = model.init_hidden(inputs.size(0), device)

            # Detach hidden states to prevent gradients flowing across batches
            hidden = (hidden[0].detach(), hidden[1].detach())

            # Forward pass (teacher forcing: inputs are true previous chars)
            logits, hidden = model(inputs, hidden)
            # logits: (batch, seq_len, vocab_size)

            # Reshape for CrossEntropyLoss: expects (N, C) and (N,)
            loss = criterion(
                logits.view(-1, vocab_size),   # (batch*seq_len, vocab_size)
                targets.view(-1)               # (batch*seq_len,)
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping to prevent exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # ── Validation phase ──────────────────────────────────────────────────
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs  = inputs.to(device)
                targets = targets.to(device)
                hidden  = model.init_hidden(inputs.size(0), device)

                logits, _ = model(inputs, hidden)
                loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        # Perplexity = exp(cross-entropy loss) — standard LM metric
        train_ppl = math.exp(avg_train_loss)
        val_ppl   = math.exp(avg_val_loss)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} (PPL: {train_ppl:.1f}) | "
              f"Val Loss: {avg_val_loss:.4f} (PPL: {val_ppl:.1f})")

        scheduler.step()

    # ── Save model checkpoint ─────────────────────────────────────────────────
    torch.save({
        "model_state": model.state_dict(),
        "vocab_size":  vocab_size,
        "embed_size":  EMBED_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
    }, SAVE_PATH)
    print(f"\nModel saved to '{SAVE_PATH}'")

    # ── Plot loss curves ───────────────────────────────────────────────────────
    epochs_range = range(1, EPOCHS + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs_range, train_losses, "b-o", label="Training Loss",   linewidth=2)
    plt.plot(epochs_range, val_losses,   "r-s", label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Character RNN – Training & Validation Loss\n"
              "Sai Charan Reddy Chitla | ID: 700773711 | UCM")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=150)
    plt.show()
    print("Loss curve saved to 'loss_curves.png'")

    return train_losses, val_losses


if __name__ == "__main__":
    train()
