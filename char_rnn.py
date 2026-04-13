"""
char_rnn.py
Character-Level RNN Language Model
CS5760 - Natural Language Processing | Homework 4
Student: Sai Charan Reddy Chitla | ID: 700773711
University of Central Missouri
"""

import torch
import torch.nn as nn


class CharRNN(nn.Module):
    """
    Character-level RNN Language Model.
    Architecture: Embedding -> LSTM -> Linear -> Softmax (via CrossEntropyLoss)
    """

    def __init__(self, vocab_size, embed_size=64, hidden_size=128, num_layers=2, dropout=0.3):
        """
        Args:
            vocab_size  (int): Number of unique characters in the vocabulary
            embed_size  (int): Dimension of character embeddings
            hidden_size (int): Number of LSTM hidden units
            num_layers  (int): Number of stacked LSTM layers
            dropout   (float): Dropout probability between LSTM layers
        """
        super(CharRNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.vocab_size  = vocab_size

        # Embedding layer: maps character indices to dense vectors
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # LSTM: processes sequence of character embeddings
        self.lstm = nn.LSTM(
            input_size  = embed_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,          # input shape: (batch, seq_len, embed_size)
            dropout     = dropout if num_layers > 1 else 0.0
        )

        # Dropout before the output layer
        self.dropout = nn.Dropout(dropout)

        # Linear layer: projects hidden state to vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden):
        """
        Forward pass through the model.

        Args:
            x      (Tensor): Input token indices, shape (batch, seq_len)
            hidden (tuple) : (h_0, c_0) LSTM hidden and cell state

        Returns:
            logits (Tensor): Shape (batch, seq_len, vocab_size) — raw scores per character
            hidden (tuple) : Updated (h_n, c_n)
        """
        # Step 1: Embed input characters
        embedded = self.embedding(x)           # (batch, seq_len, embed_size)

        # Step 2: Pass through LSTM (teacher forcing: true chars fed as input)
        out, hidden = self.lstm(embedded, hidden)  # out: (batch, seq_len, hidden_size)

        # Step 3: Apply dropout
        out = self.dropout(out)

        # Step 4: Project to vocabulary size
        logits = self.fc(out)                  # (batch, seq_len, vocab_size)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initialize hidden and cell states to zeros.

        Args:
            batch_size (int): Current batch size
            device     : torch device (cpu or cuda)

        Returns:
            (h_0, c_0): Both zeros of shape (num_layers, batch, hidden_size)
        """
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        return (h_0, c_0)


class CharDataset(torch.utils.data.Dataset):
    """
    Dataset that yields (input_sequence, target_sequence) pairs.
    Target is input shifted by one character (next-char prediction).
    """

    def __init__(self, text, char2idx, seq_len=75):
        """
        Args:
            text     (str) : Full training corpus as a string
            char2idx (dict): Mapping from character to integer index
            seq_len  (int) : Length of each training sequence
        """
        self.seq_len  = seq_len
        self.char2idx = char2idx

        # Encode entire corpus to integer indices
        self.data = torch.tensor(
            [char2idx[c] for c in text if c in char2idx],
            dtype=torch.long
        )

    def __len__(self):
        # Number of non-overlapping sequences
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        # Input: chars[idx : idx+seq_len]
        # Target: chars[idx+1 : idx+seq_len+1]  (shifted by 1)
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        return x, y


def build_vocab(text):
    """
    Build character-level vocabulary from a text string.

    Returns:
        chars    (list): Sorted list of unique characters
        char2idx (dict): char -> index mapping
        idx2char (dict): index -> char mapping
    """
    chars    = sorted(set(text))
    char2idx = {c: i for i, c in enumerate(chars)}
    idx2char = {i: c for i, c in enumerate(chars)}
    return chars, char2idx, idx2char
