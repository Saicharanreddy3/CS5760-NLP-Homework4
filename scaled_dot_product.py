"""
scaled_dot_product.py
Implements and tests the scaled dot-product attention function.

Formula: Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V

Tests:
  1. Basic correctness — shape, row-sum, output range
  2. Softmax stability check — variance before and after scaling
  3. Padding mask test — PAD positions receive near-zero attention
  4. Self-similarity test — a query attends most strongly to an identical key
  5. Multi-head usage test — attention inside a multi-head setup

CS5760 - Natural Language Processing | Homework 4
Student: Sai Charan Reddy Chitla | ID: 700773711
University of Central Missouri
"""

import math
import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Core Attention Function
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V

    Arguments:
        Q    (Tensor): Queries  — shape (..., seq_q, d_k)
        K    (Tensor): Keys     — shape (..., seq_k, d_k)
        V    (Tensor): Values   — shape (..., seq_k, d_v)
        mask (Tensor): Optional boolean mask — shape (..., seq_q, seq_k)
                       Positions where mask == 0 (False) are set to -inf
                       before softmax (used for padding or causal masking).

    Returns:
        output       (Tensor): Weighted sum of values — shape (..., seq_q, d_v)
        attn_weights (Tensor): Attention weight matrix — shape (..., seq_q, seq_k)
                               Each row sums to 1.0 (softmax output)

    Design notes:
        • Dividing by √d_k prevents the dot products from growing too large
          when d_k is high, which would push softmax into saturation zones
          and cause vanishing gradients.
        • The mask is applied BEFORE softmax by setting masked positions to
          -inf, which map to 0 after softmax.
    """
    d_k = Q.size(-1)   # Dimensionality of queries and keys

    # ── Step 1: Raw dot-product scores ────────────────────────────────────────
    # Q: (..., seq_q, d_k)  ×  Kᵀ: (..., d_k, seq_k)  →  (..., seq_q, seq_k)
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # ── Step 2: Scale by 1/√d_k ───────────────────────────────────────────────
    # Variance of Q·Kᵀ is d_k * Var(q)*Var(k), so dividing by √d_k
    # normalizes it back to ~1, keeping gradients healthy.
    scores = scores / math.sqrt(d_k)

    # ── Step 3: Apply optional mask ────────────────────────────────────────────
    # Used for: (a) padding tokens that should be ignored,
    #            (b) causal (future) masking in the decoder.
    if mask is not None:
        # Where mask is False/0, replace score with -inf → softmax gives 0
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # ── Step 4: Softmax to get attention weights ───────────────────────────────
    # Each row of scores becomes a probability distribution over keys.
    attn_weights = F.softmax(scores, dim=-1)

    # Guard against all-masked rows producing NaN after softmax(-inf, ..., -inf)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

    # ── Step 5: Weighted sum of values ────────────────────────────────────────
    # Each query position gets a blend of all value vectors, weighted by
    # how relevant each key was to that query.
    output = torch.matmul(attn_weights, V)   # (..., seq_q, d_v)

    return output, attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# Test Suite
# ─────────────────────────────────────────────────────────────────────────────

def separator(title=""):
    width = 60
    if title:
        pad = (width - len(title) - 2) // 2
        print("─" * pad + f" {title} " + "─" * (width - pad - len(title) - 2))
    else:
        print("─" * width)


def test_basic_shapes():
    """Test 1: Verify output shapes are correct."""
    separator("Test 1: Basic Shape Check")

    batch, heads, seq_len, d_k, d_v = 2, 4, 6, 16, 32
    Q = torch.randn(batch, heads, seq_len, d_k)
    K = torch.randn(batch, heads, seq_len, d_k)
    V = torch.randn(batch, heads, seq_len, d_v)

    output, attn_weights = scaled_dot_product_attention(Q, K, V)

    expected_output_shape = (batch, heads, seq_len, d_v)
    expected_attn_shape   = (batch, heads, seq_len, seq_len)

    print(f"  Input Q shape       : {tuple(Q.shape)}")
    print(f"  Input K shape       : {tuple(K.shape)}")
    print(f"  Input V shape       : {tuple(V.shape)}")
    print(f"  Output shape        : {tuple(output.shape)}  "
          f"{'✅' if tuple(output.shape) == expected_output_shape else '❌'} "
          f"(expected {expected_output_shape})")
    print(f"  Attn weights shape  : {tuple(attn_weights.shape)}  "
          f"{'✅' if tuple(attn_weights.shape) == expected_attn_shape else '❌'} "
          f"(expected {expected_attn_shape})")

    # Each row of attention weights must sum to 1
    row_sums = attn_weights.sum(dim=-1)
    max_dev  = (row_sums - 1.0).abs().max().item()
    print(f"  Attn row sums ≈ 1.0 : max deviation = {max_dev:.2e}  "
          f"{'✅' if max_dev < 1e-5 else '❌'}")


def test_softmax_stability():
    """
    Test 2: Demonstrate softmax stability with and without √d_k scaling.

    Large d_k → large dot product magnitude → softmax saturates.
    Dividing by √d_k normalizes variance back to ~1.
    """
    separator("Test 2: Softmax Stability Check")

    torch.manual_seed(42)
    batch, seq_len = 1, 5

    print(f"  {'d_k':>5} | {'Raw std':>10} | {'Scaled std':>12} | "
          f"{'Max raw softmax':>18} | {'Max scaled softmax':>20}")
    print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*12}-+-{'-'*18}-+-{'-'*20}")

    for d_k in [4, 16, 64, 256, 1024]:
        Q = torch.randn(batch, 1, seq_len, d_k)
        K = torch.randn(batch, 1, seq_len, d_k)
        V = torch.randn(batch, 1, seq_len, d_k)

        # Raw scores (no scaling)
        raw_scores    = torch.matmul(Q, K.transpose(-2, -1))
        # Scaled scores
        scaled_scores = raw_scores / math.sqrt(d_k)

        raw_std    = raw_scores.std().item()
        scaled_std = scaled_scores.std().item()

        # Max softmax value: near 1.0 means near-one-hot (saturation)
        max_raw_soft    = F.softmax(raw_scores,    dim=-1).max().item()
        max_scaled_soft = F.softmax(scaled_scores, dim=-1).max().item()

        print(f"  {d_k:>5} | {raw_std:>10.3f} | {scaled_std:>12.3f} | "
              f"{max_raw_soft:>18.4f} | {max_scaled_soft:>20.4f}")

    print()
    print("  Interpretation:")
    print("  • Without scaling, std grows as √d_k → softmax saturates (max ≈ 1.0)")
    print("  • With √d_k scaling, std ≈ 1.0 → softmax stays smooth → healthy gradients")


def test_padding_mask():
    """
    Test 3: Verify that masked positions receive ~0 attention weight.
    """
    separator("Test 3: Padding Mask")

    torch.manual_seed(7)
    batch, seq_len, d_k = 1, 5, 16

    Q = torch.randn(batch, 1, seq_len, d_k)
    K = torch.randn(batch, 1, seq_len, d_k)
    V = torch.randn(batch, 1, seq_len, d_k)

    # Mask: first 3 tokens valid, last 2 are PAD (False = masked out)
    mask = torch.tensor([[[[True, True, True, False, False]]]])
    mask = mask.expand(batch, 1, seq_len, seq_len)

    output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

    print(f"  Mask pattern (True=attend, False=PAD): {mask[0,0,0].tolist()}")
    print(f"  Attention weights for query position 0:")
    print(f"    {attn_weights[0, 0, 0].tolist()}")

    pad_attn = attn_weights[0, 0, :, 3:].max().item()
    print(f"  Max attention on PAD columns (should be ≈ 0): {pad_attn:.6f}  "
          f"{'✅' if pad_attn < 1e-5 else '❌'}")


def test_self_similarity():
    """
    Test 4: A query vector should attend most strongly to an identical key.
    """
    separator("Test 4: Self-Similarity Attention")

    d_k = 16
    # Create 4 distinct key/query vectors
    keys = torch.randn(4, d_k)

    # Query = keys[2] exactly
    query_idx = 2
    Q = keys[query_idx].unsqueeze(0).unsqueeze(0).unsqueeze(0)   # (1,1,1,d_k)
    K = keys.unsqueeze(0).unsqueeze(0)                            # (1,1,4,d_k)
    V = torch.eye(4).unsqueeze(0).unsqueeze(0)                    # Identity as values

    _, attn_weights = scaled_dot_product_attention(Q, K, V)

    weights = attn_weights[0, 0, 0].tolist()
    max_pos = attn_weights[0, 0, 0].argmax().item()

    print(f"  Query is identical to key at position {query_idx}")
    print(f"  Attention weights: {[f'{w:.4f}' for w in weights]}")
    print(f"  Highest weight at position: {max_pos}  "
          f"{'✅' if max_pos == query_idx else '❌'} (expected {query_idx})")


def test_multihead_integration():
    """
    Test 5: Verify attention works correctly inside a multi-head setting.
    Checks each head independently, confirms all weights sum to 1.
    """
    separator("Test 5: Multi-Head Integration")

    torch.manual_seed(0)
    batch, num_heads, seq_len, d_k = 3, 8, 10, 32

    Q = torch.randn(batch, num_heads, seq_len, d_k)
    K = torch.randn(batch, num_heads, seq_len, d_k)
    V = torch.randn(batch, num_heads, seq_len, d_k)

    output, attn_weights = scaled_dot_product_attention(Q, K, V)

    # All rows across all batches and heads must sum to 1
    row_sums = attn_weights.sum(dim=-1)     # (batch, heads, seq)
    max_dev  = (row_sums - 1.0).abs().max().item()
    all_pos  = (attn_weights >= 0).all().item()

    print(f"  Config: batch={batch}, heads={num_heads}, seq={seq_len}, d_k={d_k}")
    print(f"  Output shape     : {tuple(output.shape)}")
    print(f"  Attn weights shape: {tuple(attn_weights.shape)}")
    print(f"  All weights ≥ 0  : {all_pos}  {'✅' if all_pos else '❌'}")
    print(f"  All rows sum to 1: max deviation = {max_dev:.2e}  "
          f"{'✅' if max_dev < 1e-5 else '❌'}")

    # Print the attention matrix for head 0, batch 0
    print(f"\n  Attention weight matrix (batch 0, head 0, {seq_len}×{seq_len}):")
    mat = attn_weights[0, 0].numpy()
    header = "        " + "".join(f"  pos{j:<2}" for j in range(seq_len))
    print(header)
    for i in range(seq_len):
        row = "".join(f"  {mat[i,j]:.3f}" for j in range(seq_len))
        print(f"  pos{i:<3}{row}")


def test_output_values():
    """
    Test 6: Print output vectors and verify they are convex combinations of V.
    """
    separator("Test 6: Output Vectors")

    torch.manual_seed(3)
    seq_len, d_k = 4, 8

    # Simple 1-batch, 1-head case for clarity
    Q = torch.randn(1, 1, seq_len, d_k)
    K = torch.randn(1, 1, seq_len, d_k)
    V = torch.randn(1, 1, seq_len, d_k)

    output, attn_weights = scaled_dot_product_attention(Q, K, V)

    print(f"  Value vectors (shape {tuple(V.shape)}):")
    for i in range(seq_len):
        v = V[0, 0, i].tolist()
        print(f"    V[{i}]: [{', '.join(f'{x:.3f}' for x in v)}]")

    print(f"\n  Attention weights (row = query, col = key):")
    w = attn_weights[0, 0]
    for i in range(seq_len):
        print(f"    Query {i}: [{', '.join(f'{x:.4f}' for x in w[i].tolist())}]  "
              f"(sum={w[i].sum():.4f})")

    print(f"\n  Output vectors (weighted combination of V):")
    for i in range(seq_len):
        o = output[0, 0, i].tolist()
        print(f"    Out[{i}]: [{', '.join(f'{x:.3f}' for x in o)}]")

    # Manually verify output[0] = sum_j(attn[0,j] * V[j])
    manual = sum(attn_weights[0, 0, 0, j].item() * V[0, 0, j] for j in range(seq_len))
    diff = (output[0, 0, 0] - manual).abs().max().item()
    print(f"\n  Manual re-computation of Out[0] matches: max diff = {diff:.2e}  "
          f"{'✅' if diff < 1e-5 else '❌'}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Scaled Dot-Product Attention — CS5760 Homework 4")
    print("  Sai Charan Reddy Chitla | ID: 700773711 | UCM")
    print("=" * 60)
    print()
    print("  Formula: Attention(Q,K,V) = softmax( Q·Kᵀ / √d_k ) · V")
    print()

    test_basic_shapes()
    print()
    test_softmax_stability()
    print()
    test_padding_mask()
    print()
    test_self_similarity()
    print()
    test_multihead_integration()
    print()
    test_output_values()

    separator()
    print("All tests complete.")
    separator()


if __name__ == "__main__":
    main()
