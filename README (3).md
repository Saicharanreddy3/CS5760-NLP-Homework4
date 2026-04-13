# CS5760 – Natural Language Processing | Homework 4

## Student Information

| Field | Details |
|---|---|
| **Name** | Sai Charan Reddy Chitla |
| **Student ID** | 700773711 |
| **University** | University of Central Missouri |
| **Course** | CS5760 – Natural Language Processing |
| **Semester** | Spring 2026 |

---

## Repository Structure

```
├── README.md                        # This file
├── Homework_4_Answered.docx         # Completed written answers (Q3–Q8 + Part I)
├── q1_char_rnn/
│   ├── char_rnn.py                  # Character-level RNN Language Model
│   ├── train.py                     # Training script with teacher forcing
│   ├── generate.py                  # Temperature-controlled text generation
│   └── data/
│       └── corpus.txt               # Training corpus (~50-200 KB plain text)
├── q2_transformer_encoder/
│   ├── transformer_encoder.py       # Mini Transformer Encoder implementation
│   ├── positional_encoding.py       # Sinusoidal positional encoding
│   ├── attention.py                 # Self-attention + multi-head attention
│   └── attention_heatmap.png        # Visualized attention weights
└── q3_scaled_attention/
    └── scaled_dot_product.py        # Scaled dot-product attention function + tests
```

---

## Overview of All Questions

### Written Questions (Q6, Q7, Q8, Part I)

All written answers are in `Homework_4_Answered.docx`. Below is a summary of the work done for each.

---

### Q6 – Multi-Input Feedforward Neural Network

**Problem:** 3 inputs (x₁=2, x₂=1, x₃=3), 1 hidden layer of 2 sigmoid units, 1 sigmoid output.

**Approach:**
1. Append the bias term to the input vector: `x_ext = [2, 1, 3, 1]`
2. Compute hidden pre-activations by multiplying `x_ext` with weight matrix `A`
3. Apply sigmoid activation to get hidden outputs `h₁`, `h₂`
4. Append bias and multiply by weight vector `B` to get output pre-activation
5. Apply sigmoid to produce final output `y`
6. Compute binary cross-entropy loss against true label `t=1`

**Key Results:**

| Step | Value |
|---|---|
| Pre-activation z₁ | 0.3 |
| Pre-activation z₂ | 1.1 |
| Hidden activation h₁ | σ(0.3) ≈ 0.5744 |
| Hidden activation h₂ | σ(1.1) ≈ 0.7503 |
| Output pre-activation z_out | ≈ 0.0017 |
| Output y | σ(0.0017) ≈ 0.5004 |
| Binary Cross-Entropy Loss | ≈ **0.6914** |

**Explanation:** The loss ≈ 0.6914 is close to ln(2) ≈ 0.693, which makes sense — the network output is ~0.5, indicating maximum uncertainty. The network has not yet learned to distinguish the input pattern.

---

### Q7 – XOR with Extended ReLU Network

**Problem:** Start from the 2-hidden-unit XOR ReLU network and add a 3rd hidden unit:
- `h₃ = ReLU(2x₁ − x₂)`
- New output: `y = ReLU(h₁ − 2h₂ + h₃)`

**Approach:** Manually compute all intermediate values for each of the 4 XOR input pairs.

**Results Table:**

| Input | h₁ | h₂ | h₃ | y (extended) | XOR (expected) | Correct? |
|---|---|---|---|---|---|---|
| (0,0) | 0 | 0 | 0 | 0 | 0 | ✅ |
| (0,1) | 1 | 0 | 0 | 1 | 1 | ✅ |
| (1,0) | 1 | 0 | 2 | **3** | 1 | ❌ |
| (1,1) | 2 | 1 | 1 | **1** | 0 | ❌ |

**Key Finding:** The extended network does **NOT** compute XOR correctly. The extra unit `h₃ = ReLU(2x₁−x₂)` introduces a positive contribution whenever `x₁ > 0`, distorting the output for inputs (1,0) and (1,1).

**Decision Boundary Comparison:**
- **Original (2 hidden units):** Creates a symmetric "band" along x₁+x₂, correctly separating XOR inputs along x₁+x₂ = 0.5 and 1.5.
- **Extended (3 hidden units):** The boundary is warped by the diagonal 2x₁−x₂=0, breaking the symmetry needed for XOR.

---

### Q8 – Decision Boundary and Misclassification

**Problem:** Perceptron with `w₁=1, w₂=−2, b=1`. Dataset: (2,1)→1, (1,3)→0, (3,2)→1, (0,1)→0.

**Decision boundary equation:**
```
x₁ − 2x₂ + 1 = 0   →   x₁ = 2x₂ − 1
```

**Classification results:**

| Point | True Label | Score (x₁−2x₂+1) | Predicted | Result |
|---|---|---|---|---|
| (2, 1) | 1 | 2−2+1 = **1** | 1 | ✅ Correct |
| (1, 3) | 0 | 1−6+1 = **−4** | 0 | ✅ Correct |
| (3, 2) | 1 | 3−4+1 = **0** | 0 | ❌ Misclassified |
| (0, 1) | 0 | 0−2+1 = **−1** | 0 | ✅ Correct |

**Perceptron loss = 1** (one misclassified point: (3,2))

**Weight update (η=0.5 on first mistake — point (3,2), t=1, ŷ=0):**
```
w₁_new = 1   + 0.5 × 1 × 3 = 2.5
w₂_new = −2  + 0.5 × 1 × 2 = −1.0
b_new  = 1   + 0.5 × 1 × 1 = 1.5
```

---

### Part I – Short Answer Theory Questions

#### Q3 – Neural Network Structure & Activation

**(a) Why non-linear activations are necessary:**
Without non-linearity, any stack of linear layers collapses to a single linear transformation. Non-linear activations (ReLU, sigmoid, tanh) allow the network to approximate any continuous function (Universal Approximation Theorem) and learn complex, non-linear decision boundaries.

**(b) Why deep networks outperform shallow models:**
Deep networks learn hierarchical representations — lower layers extract simple features, higher layers combine them into abstract concepts. This compositional structure is far more expressive and parameter-efficient than the flat linear boundaries that logistic regression can produce.

---

#### Part I, Q1 – RNN Families & Use-Cases

| Task | Pattern | Reason |
|---|---|---|
| Next-word prediction | Many-to-many (aligned) | Output at every step, same length as input |
| Sentiment of a sentence | Many-to-one | Entire sequence → single label at the end |
| NER | Many-to-many (aligned) | Each token gets its own entity tag |
| Machine translation | Many-to-many (unaligned) | Source and target have different lengths |

**Unrolling & BPTT:** Unrolling expands the RNN into a feed-forward-like graph across time steps, letting standard backpropagation compute gradients through all steps while sharing the same weights at each position.

---

#### Part I, Q2 – Vanishing Gradients & Remedies

**Problem:** Gradients shrink exponentially as they flow back through many time steps (repeated multiplication by Wʰʰ < 1), making it impossible to learn long-range dependencies.

**Architectural solutions:**
- **LSTM:** Cell state provides an additive (not multiplicative) gradient path through time via forget/input/output gates.
- **GRU:** Reset and update gates control gradient flow with fewer parameters than LSTM.

**Training technique:** **Gradient clipping** — rescale the gradient norm to a fixed threshold τ before the update step, preventing instability from explosive gradients.

---

#### Part I, Q3 – LSTM Gates & Cell State

| Gate | Activation | Role |
|---|---|---|
| Forget gate | Sigmoid | Decides what fraction of C_{t-1} to erase |
| Input gate | Sigmoid + tanh | Decides what new information to write to C_t |
| Output gate | Sigmoid | Controls what part of C_t is exposed as h_t |

The **cell state** acts as a "gradient highway" — it flows through additive updates rather than repeated multiplications, so gradients can propagate over hundreds of steps without vanishing.

---

#### Part I, Q4 – Self-Attention

- **Query (Q):** What information am I looking for?
- **Key (K):** What information do I contain?
- **Value (V):** What information do I return when selected?

**Formula:**
```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

**Why divide by √d_k:** Dot products grow in magnitude with dimension d_k. Without scaling, softmax becomes saturated (near one-hot), causing vanishing gradients. Dividing by √d_k normalizes variance back to ~1.

---

#### Part I, Q5 – Multi-Head Attention & Residual Connections

**Multi-head attention:** Multiple heads learn different Q/K/V projections in parallel, each potentially specializing in a different type of relationship (coreference, syntax, position). Their outputs are concatenated and projected — richer than any single head.

**Add & Norm benefits:**
1. **Residual connection:** Creates a direct gradient path, stabilizing training in deep networks.
2. **Layer normalization:** Reduces internal covariate shift and speeds up convergence.

**Example head specialization:** One head captures subject–verb agreement; another tracks pronoun–antecedent coreference across longer distances.

---

#### Part I, Q6 – Encoder–Decoder with Masked Attention

**Masked self-attention in decoder:** Prevents the decoder from attending to future positions during training (teacher forcing), enforcing the autoregressive constraint — each token is predicted from only prior tokens.

**Encoder self-attention vs. cross-attention:**
- **Encoder self-attention:** Q, K, V all come from the source; produces bidirectional context.
- **Cross-attention:** Q from decoder, K/V from encoder; bridges source and target sequences.

**Autoregressive generation:** At each step, append the previously generated token, re-run the decoder with the growing sequence, take softmax over vocabulary, sample/argmax the next token, repeat until `<EOS>`.

---

## Programming Questions

### Q1 – Character-Level RNN Language Model

**Goal:** Train a character-level RNN to predict the next character given all previous characters.

**Architecture:**
```
Input characters → Embedding(vocab_size, 64)
                 → LSTM(64, 128, num_layers=2)
                 → Linear(128, vocab_size)
                 → Softmax
```

**Training setup:**
- Teacher forcing: ground-truth previous character is fed as input at each step
- Loss: Cross-entropy over character vocabulary
- Optimizer: Adam (lr=0.001)
- Epochs: 10 | Batch size: 64 | Sequence length: 75

**Temperature-controlled generation:**

| Temperature (τ) | Effect | Sample Quality |
|---|---|---|
| 0.7 | Sharpens distribution → more deterministic | Grammatical but repetitive |
| 1.0 | Raw model probabilities | Balanced creativity |
| 1.2 | Flattens distribution → more random | Creative but noisier |

**Reflection:**
- **Sequence length:** Longer windows (100 vs 25) improve long-range coherence but increase vanishing gradient risk and training time.
- **Hidden size:** Larger hidden size (256 vs 64) captures richer character patterns but risks overfitting on small corpora.
- **Temperature:** Acts as a creativity dial — lower τ exploits learned patterns, higher τ explores the distribution more freely. This directly maps to the sampling loop concept from lectures.

---

### Q2 – Mini Transformer Encoder

**Goal:** Build a mini Transformer Encoder that produces contextual word embeddings for a batch of sentences.

**Architecture:**
```
Input tokens → Embedding (d_model=64)
             → Sinusoidal Positional Encoding
             → Self-Attention (single head)
             → Multi-Head Attention (4 heads, d_k=16 each)
             → Add & Norm
             → Feed-Forward (64 → 256 → 64, ReLU)
             → Add & Norm
             → Contextual Embeddings output
```

**Sinusoidal positional encoding:**
```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

**Outputs shown:**
- Input token index sequences
- Final contextual embeddings: shape `[batch_size, seq_len, d_model]`
- Attention heatmap: `seq_len × seq_len` matrix showing which words attend to which

**What the heatmap reveals:** Words like adjectives tend to attend strongly to the nouns they modify; verbs attend to their subject and object tokens.

---

### Q3 – Scaled Dot-Product Attention

**Goal:** Implement `Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V` in PyTorch.

**Implementation summary:**
```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1))  # raw dot products
    scores = scores / math.sqrt(d_k)               # scale
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)        # normalize
    output = torch.matmul(attn_weights, V)          # weighted sum
    return output, attn_weights
```

**Softmax stability check (tested with d_k=16):**

| | Std of scores |
|---|---|
| Before scaling | ~√d_k ≈ 4.0 |
| After scaling by √d_k | ~1.0 |

Scaling is critical — without it, softmax saturates to near-one-hot and gradients vanish.

**Outputs verified:**
- Attention weight matrix: shape `(batch, heads, seq_len, seq_len)`, each row sums to 1
- Output vectors: shape `(batch, heads, seq_len, d_v)` — weighted combinations of Values

---

## How to Run the Code

### Requirements
```bash
pip install torch torchvision matplotlib numpy
```

### Q1 – Character RNN
```bash
cd q1_char_rnn/
python train.py          # trains the model, saves checkpoint
python generate.py       # generates text at τ = 0.7, 1.0, 1.2
```

### Q2 – Transformer Encoder
```bash
cd q2_transformer_encoder/
python transformer_encoder.py   # runs encoder, prints embeddings + heatmap
```

### Q3 – Scaled Dot-Product Attention
```bash
cd q3_scaled_attention/
python scaled_dot_product.py    # runs tests and prints results
```

---

## Key Concepts Covered

| Concept | Where Used |
|---|---|
| Sigmoid activation & forward pass | Q6 |
| ReLU, decision boundary, XOR | Q7 |
| Perceptron rule & weight update | Q8 |
| Vanishing gradients, LSTM, GRU | Part I Q2, Q3 |
| Self-attention, Q/K/V, √d_k scaling | Part I Q4, Programming Q3 |
| Multi-head attention, residual connections | Part I Q5, Programming Q2 |
| Encoder-decoder, masked attention | Part I Q6 |
| Teacher forcing, temperature sampling | Programming Q1 |
| Sinusoidal positional encoding | Programming Q2 |

---

*Submitted by Sai Charan Reddy Chitla (700773711) — University of Central Missouri*
