"""
transformer_encoder.py
Mini Transformer Encoder for sentence processing.

Implements from scratch:
  - Tokenization & embedding
  - Sinusoidal positional encoding
  - Scaled dot-product self-attention
  - Multi-head attention (4 heads)
  - Position-wise feed-forward network
  - Add & Norm (residual + LayerNorm)
  - Attention heatmap visualization

CS5760 - Natural Language Processing | Homework 4
Student: Sai Charan Reddy Chitla | ID: 700773711
University of Central Missouri
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset: 10 short sentences
# ─────────────────────────────────────────────────────────────────────────────

SENTENCES = [
    "the cat sat on the mat",
    "deep learning is very powerful",
    "the dog chased the ball quickly",
    "natural language processing is fun",
    "transformers use self attention",
    "the sky is blue and clear",
    "she reads books every single day",
    "neural networks learn from data",
    "the quick brown fox jumps",
    "attention is all you need",
]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tokenization
# ─────────────────────────────────────────────────────────────────────────────

def build_vocab(sentences):
    """Build word-level vocabulary from sentence list."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for sent in sentences:
        for word in sent.lower().split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def tokenize(sentences, vocab, max_len=None):
    """
    Convert sentences to padded integer tensors.

    Returns:
        tokens  (Tensor): Shape (batch, max_len) — padded token indices
        lengths (list)  : Actual length of each sentence
    """
    tokenized = [[vocab.get(w, vocab["<UNK>"]) for w in s.lower().split()]
                 for s in sentences]
    lengths = [len(t) for t in tokenized]

    if max_len is None:
        max_len = max(lengths)

    # Pad shorter sequences with 0 (<PAD>)
    padded = [t + [0] * (max_len - len(t)) for t in tokenized]
    return torch.tensor(padded, dtype=torch.long), lengths


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sinusoidal Positional Encoding
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Adds sinusoidal positional encodings to token embeddings.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    This allows the model to distinguish token positions without
    requiring learned position embeddings.
    """

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the positional encoding table once
        pe  = torch.zeros(max_len, d_model)            # (max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        # Compute division term: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div_term)   # Even indices: sin
        pe[:, 1::2] = torch.cos(pos * div_term)   # Odd  indices: cos

        # Add batch dimension: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        # Register as buffer (not a parameter, but saved with the model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        Add positional encoding to input embeddings.

        Args:
            x (Tensor): Shape (batch, seq_len, d_model)
        Returns:
            (Tensor): Same shape, with PE added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Scaled Dot-Product Attention
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Formula: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V

    Args:
        Q    (Tensor): Queries  — shape (batch, heads, seq, d_k)
        K    (Tensor): Keys     — shape (batch, heads, seq, d_k)
        V    (Tensor): Values   — shape (batch, heads, seq, d_v)
        mask (Tensor): Optional padding mask — shape (batch, 1, 1, seq)

    Returns:
        output       (Tensor): (batch, heads, seq, d_v)
        attn_weights (Tensor): (batch, heads, seq, seq)
    """
    d_k = Q.size(-1)

    # Step 1: Dot product between queries and keys
    scores = torch.matmul(Q, K.transpose(-2, -1))   # (batch, heads, seq, seq)

    # Step 2: Scale to prevent softmax saturation
    scores = scores / math.sqrt(d_k)

    # Step 3: Apply padding mask (set PAD positions to -inf so they get ~0 attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # Step 4: Softmax over last dimension (key positions)
    attn_weights = F.softmax(scores, dim=-1)

    # Handle NaN from fully-masked rows (all-PAD sequences)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

    # Step 5: Weighted sum of values
    output = torch.matmul(attn_weights, V)           # (batch, heads, seq, d_v)

    return output, attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# 5. Multi-Head Attention
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention module.

    Projects Q, K, V into h different subspaces, runs attention in
    parallel across all heads, then concatenates and projects back.

    Each head learns to attend to different types of relationships
    (e.g., one head for syntax, another for semantics).
    """

    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model   (int): Total embedding dimension
            num_heads (int): Number of attention heads (must divide d_model)
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads   # Dimension per head

        # Linear projections for Q, K, V and the output
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        # Store last attention weights for visualization
        self.attn_weights = None

    def split_heads(self, x):
        """
        Reshape from (batch, seq, d_model) to (batch, heads, seq, d_k).
        This allows parallel attention across all heads.
        """
        batch, seq, _ = x.size()
        x = x.view(batch, seq, self.num_heads, self.d_k)
        return x.transpose(1, 2)   # (batch, heads, seq, d_k)

    def forward(self, x, mask=None):
        """
        Args:
            x    (Tensor): Input — shape (batch, seq_len, d_model)
            mask (Tensor): Optional padding mask

        Returns:
            output (Tensor): Shape (batch, seq_len, d_model)
        """
        # Step 1: Linear projections
        Q = self.W_Q(x)   # (batch, seq, d_model)
        K = self.W_K(x)
        V = self.W_V(x)

        # Step 2: Split into multiple heads
        Q = self.split_heads(Q)   # (batch, heads, seq, d_k)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Step 3: Scaled dot-product attention for all heads in parallel
        attn_out, self.attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        # attn_out:    (batch, heads, seq, d_k)
        # attn_weights: (batch, heads, seq, seq)

        # Step 4: Concatenate heads — reshape back to (batch, seq, d_model)
        batch, _, seq, _ = attn_out.size()
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)

        # Step 5: Final linear projection
        output = self.W_O(attn_out)   # (batch, seq, d_model)

        return output


# ─────────────────────────────────────────────────────────────────────────────
# 6. Position-wise Feed-Forward Network
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Position-wise feed-forward network applied independently to each token.

    FFN(x) = max(0, x·W₁ + b₁)·W₂ + b₂

    The inner dimension (d_ff) is typically 4× d_model.
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1  = nn.Linear(d_model, d_ff)
        self.linear2  = nn.Linear(d_ff, d_model)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x):
        # Expand → ReLU → Dropout → Contract
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ─────────────────────────────────────────────────────────────────────────────
# 7. Encoder Layer (one block)
# ─────────────────────────────────────────────────────────────────────────────

class EncoderLayer(nn.Module):
    """
    One Transformer Encoder layer:
      Sub-layer 1: Multi-Head Self-Attention  + Add & Norm
      Sub-layer 2: Position-wise Feed-Forward + Add & Norm

    Add & Norm = Residual connection + Layer Normalization
      - Residual: creates a gradient highway, stabilizes deep training
      - LayerNorm: normalizes each token's representation, speeds convergence
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn  = MultiHeadAttention(d_model, num_heads)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Sub-layer 1: Self-attention with residual + norm
        attn_out = self.self_attn(x, mask)
        x = self.norm1(x + self.dropout(attn_out))   # Add & Norm

        # Sub-layer 2: Feed-forward with residual + norm
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))     # Add & Norm

        return x


# ─────────────────────────────────────────────────────────────────────────────
# 8. Full Transformer Encoder
# ─────────────────────────────────────────────────────────────────────────────

class TransformerEncoder(nn.Module):
    """
    Mini Transformer Encoder:
      Embedding → Positional Encoding → N × EncoderLayer
    """

    def __init__(self, vocab_size, d_model=64, num_heads=4,
                 d_ff=256, num_layers=2, dropout=0.1, max_len=512):
        """
        Args:
            vocab_size (int): Vocabulary size
            d_model    (int): Embedding and hidden dimension (must be divisible by num_heads)
            num_heads  (int): Number of attention heads
            d_ff       (int): Feed-forward inner dimension
            num_layers (int): Number of stacked encoder layers
            dropout  (float): Dropout probability
            max_len    (int): Maximum sequence length for positional encoding
        """
        super(TransformerEncoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.layers    = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

        # Store attention weights from all layers for visualization
        self.all_attn_weights = []

    def make_padding_mask(self, tokens):
        """
        Create a mask that hides <PAD> tokens (index 0).
        Shape: (batch, 1, 1, seq_len) — broadcastable over heads and queries.
        """
        return (tokens != 0).unsqueeze(1).unsqueeze(2)

    def forward(self, tokens):
        """
        Args:
            tokens (Tensor): Token indices, shape (batch, seq_len)

        Returns:
            output (Tensor): Contextual embeddings, shape (batch, seq_len, d_model)
        """
        mask = self.make_padding_mask(tokens)

        # Step 1: Embed tokens and scale (common practice: multiply by sqrt(d_model))
        x = self.embedding(tokens) * math.sqrt(self.d_model)

        # Step 2: Add positional encoding
        x = self.pos_enc(x)

        # Step 3: Pass through each encoder layer
        self.all_attn_weights = []
        for layer in self.layers:
            x = layer(x, mask)
            # Save attention weights for visualization
            self.all_attn_weights.append(
                layer.self_attn.attn_weights.detach().cpu()
            )

        # Final layer norm
        output = self.norm(x)
        return output


# ─────────────────────────────────────────────────────────────────────────────
# 9. Attention Heatmap Visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_heatmap(attn_weights, tokens, sentence_idx=0, head_idx=0,
                           layer_idx=0, save_path="attention_heatmap.png"):
    """
    Visualize the attention weight matrix as a heatmap.

    Each cell (i, j) shows how much token i attends to token j.
    High values mean strong attention; near-zero means little relevance.

    Args:
        attn_weights (Tensor): Shape (batch, heads, seq, seq)
        tokens       (list)  : List of token strings for axis labels
        sentence_idx (int)   : Which sentence in the batch to plot
        head_idx     (int)   : Which attention head to visualize
        layer_idx    (int)   : Which encoder layer the weights came from
        save_path    (str)   : File path to save the figure
    """
    # Extract single head for one sentence: (seq, seq)
    weights = attn_weights[sentence_idx, head_idx].numpy()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)

    # Axis labels
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(tokens, fontsize=10)

    # Annotate each cell with the attention value
    for i in range(len(tokens)):
        for j in range(len(tokens)):
            val = weights[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("Key (attended to)", fontsize=11)
    ax.set_ylabel("Query (attending from)", fontsize=11)
    ax.set_title(
        f"Attention Heatmap — Layer {layer_idx+1}, Head {head_idx+1}\n"
        f"Sentence: \"{' '.join(tokens)}\"\n"
        f"Sai Charan Reddy Chitla | ID: 700773711 | UCM",
        fontsize=10, pad=12
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Attention heatmap saved to '{save_path}'")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Main: run the encoder and display outputs
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Config ────────────────────────────────────────────────────────────────
    D_MODEL    = 64     # Embedding/hidden dimension
    NUM_HEADS  = 4      # Attention heads (d_k = 64/4 = 16 per head)
    D_FF       = 256    # Feed-forward inner dimension (4× d_model)
    NUM_LAYERS = 2      # Encoder depth
    DROPOUT    = 0.0    # Disable dropout for deterministic demo output

    torch.manual_seed(42)   # Reproducibility

    # ── Vocabulary & tokenization ──────────────────────────────────────────────
    vocab  = build_vocab(SENTENCES)
    tokens, lengths = tokenize(SENTENCES, vocab)
    vocab_size = len(vocab)

    print("=" * 60)
    print("Mini Transformer Encoder — CS5760 Homework 4")
    print("Sai Charan Reddy Chitla | ID: 700773711 | UCM")
    print("=" * 60)
    print(f"\nVocabulary size : {vocab_size}")
    print(f"Number of sentences: {len(SENTENCES)}")
    print(f"Padded token shape : {tokens.shape}")
    print(f"d_model={D_MODEL}, num_heads={NUM_HEADS}, d_ff={D_FF}, layers={NUM_LAYERS}")

    # ── Print input tokens ─────────────────────────────────────────────────────
    print("\n── Input Token Indices ─────────────────────────────────────")
    for i, (sent, toks) in enumerate(zip(SENTENCES, tokens.tolist())):
        actual = toks[:lengths[i]]   # Remove padding for display
        print(f"  [{i+1}] '{sent}'")
        print(f"       Tokens: {actual}")

    # ── Build and run encoder ──────────────────────────────────────────────────
    model = TransformerEncoder(
        vocab_size = vocab_size,
        d_model    = D_MODEL,
        num_heads  = NUM_HEADS,
        d_ff       = D_FF,
        num_layers = NUM_LAYERS,
        dropout    = DROPOUT,
    )
    model.eval()

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    with torch.no_grad():
        embeddings = model(tokens)   # (batch=10, max_seq_len, d_model=64)

    # ── Print final contextual embeddings ─────────────────────────────────────
    print("\n── Final Contextual Embeddings ─────────────────────────────")
    print(f"  Output shape: {tuple(embeddings.shape)}  "
          f"(batch={embeddings.shape[0]}, seq_len={embeddings.shape[1]}, d_model={embeddings.shape[2]})")
    print()
    for i, sent in enumerate(SENTENCES[:3]):   # Show first 3 for brevity
        print(f"  Sentence {i+1}: '{sent}'")
        words = sent.lower().split()
        for j, word in enumerate(words):
            vec = embeddings[i, j].numpy()
            # Show first 8 dimensions of each token's contextual embedding
            print(f"    '{word:15s}': [{', '.join(f'{v:.3f}' for v in vec[:8])}, ...]")
        print()

    # ── Attention heatmap ──────────────────────────────────────────────────────
    print("── Attention Heatmap ────────────────────────────────────────")
    # Visualize attention for sentence 0 (first sentence), layer 0, head 0
    sent_idx = 0
    sent_words = SENTENCES[sent_idx].lower().split()
    attn_w = model.all_attn_weights[0]   # Layer 1 attention weights

    print(f"  Plotting attention for: '{SENTENCES[sent_idx]}'")
    print(f"  Layer 1, Head 1 — attention matrix ({len(sent_words)}×{len(sent_words)}):")

    # Extract and print the attention matrix numerically
    mat = attn_w[sent_idx, 0, :len(sent_words), :len(sent_words)].numpy()
    print(f"\n  {'':15s}" + "  ".join(f"{w:>8s}" for w in sent_words))
    for i, row_word in enumerate(sent_words):
        row = "  ".join(f"{mat[i,j]:8.3f}" for j in range(len(sent_words)))
        print(f"  {row_word:15s}{row}")

    # Plot and save the heatmap
    plot_attention_heatmap(
        attn_weights = attn_w,
        tokens       = sent_words,
        sentence_idx = sent_idx,
        head_idx     = 0,
        layer_idx    = 0,
        save_path    = "attention_heatmap.png"
    )

    # Also show head 1 (likely learns different relationships)
    plot_attention_heatmap(
        attn_weights = attn_w,
        tokens       = sent_words,
        sentence_idx = sent_idx,
        head_idx     = 1,
        layer_idx    = 0,
        save_path    = "attention_heatmap_head2.png"
    )


if __name__ == "__main__":
    main()
