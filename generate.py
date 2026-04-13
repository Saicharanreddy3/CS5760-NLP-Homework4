"""
generate.py
Temperature-controlled text generation from a trained CharRNN model.

Demonstrates the effect of temperature τ on generation quality:
  τ < 1.0 → sharper distribution → more deterministic / repetitive
  τ = 1.0 → raw model probabilities
  τ > 1.0 → flatter distribution → more creative / noisy

CS5760 - Natural Language Processing | Homework 4
Student: Sai Charan Reddy Chitla | ID: 700773711
University of Central Missouri
"""

import torch
import torch.nn.functional as F

from char_rnn import CharRNN


# ─────────────────────────────────────────────────────────────────────────────
# Generation settings
# ─────────────────────────────────────────────────────────────────────────────
CHECKPOINT_PATH = "model_checkpoint.pt"
VOCAB_PATH      = "vocab.pt"
SEED_TEXT       = "the "          # Seed characters to prime the model
GEN_LENGTH      = 300             # Characters to generate per sample
TEMPERATURES    = [0.7, 1.0, 1.2] # Three temperature settings to compare


def load_model(checkpoint_path, vocab_path, device):
    """
    Load the trained model and vocabulary from disk.

    Returns:
        model    (CharRNN): Loaded model in eval mode
        char2idx (dict)   : Character to index mapping
        idx2char (dict)   : Index to character mapping
    """
    # Load vocabulary
    vocab     = torch.load(vocab_path, map_location=device)
    char2idx  = vocab["char2idx"]
    idx2char  = vocab["idx2char"]

    # Load model architecture parameters and weights
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = CharRNN(
        vocab_size  = ckpt["vocab_size"],
        embed_size  = ckpt["embed_size"],
        hidden_size = ckpt["hidden_size"],
        num_layers  = ckpt["num_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()  # Disable dropout during generation

    return model, char2idx, idx2char


def generate(model, seed_text, char2idx, idx2char, length=300, temperature=1.0, device="cpu"):
    """
    Generate text autoregressively using temperature-controlled sampling.

    At each step:
      1. Feed current character through the model
      2. Get logits over the vocabulary
      3. Divide logits by temperature τ before softmax
      4. Sample the next character from the resulting distribution
      5. Append to output and repeat

    Args:
        model       (CharRNN): Trained model
        seed_text   (str)    : Seed string to prime the hidden state
        char2idx    (dict)   : char → index
        idx2char    (dict)   : index → char
        length      (int)    : Number of characters to generate
        temperature (float)  : Sampling temperature τ
        device               : torch device

    Returns:
        generated (str): The full generated text (seed + new characters)
    """
    generated = seed_text

    with torch.no_grad():
        # ── Prime the model with the seed text ────────────────────────────────
        # Initialize hidden state
        hidden = model.init_hidden(batch_size=1, device=device)

        # Feed each seed character to build up the hidden state
        for char in seed_text[:-1]:
            if char not in char2idx:
                continue
            idx   = torch.tensor([[char2idx[char]]], dtype=torch.long).to(device)
            _, hidden = model(idx, hidden)

        # ── Autoregressive generation loop ────────────────────────────────────
        # Start generation from the last character of the seed
        last_char = seed_text[-1] if seed_text[-1] in char2idx else seed_text[0]
        current_idx = torch.tensor([[char2idx[last_char]]], dtype=torch.long).to(device)

        for _ in range(length):
            # Forward pass: get logits for next character
            logits, hidden = model(current_idx, hidden)
            # logits shape: (1, 1, vocab_size) → squeeze to (vocab_size,)
            logits = logits.squeeze()

            # ── Temperature scaling ───────────────────────────────────────────
            # Divide logits by τ before softmax:
            #   τ < 1 → sharper peaks (more confident predictions)
            #   τ > 1 → flatter distribution (more exploration)
            scaled_logits = logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)

            # ── Sample next character ─────────────────────────────────────────
            # torch.multinomial draws one sample from the categorical distribution
            next_idx = torch.multinomial(probs, num_samples=1)

            # Convert index back to character
            next_char  = idx2char[next_idx.item()]
            generated += next_char

            # Feed generated character as next input (autoregressive)
            current_idx = next_idx.unsqueeze(0)  # shape: (1, 1)

    return generated


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating on: {device}\n")

    # Load trained model
    try:
        model, char2idx, idx2char = load_model(CHECKPOINT_PATH, VOCAB_PATH, device)
        print(f"Model loaded from '{CHECKPOINT_PATH}'")
        print(f"Vocabulary size: {len(char2idx)} characters\n")
    except FileNotFoundError:
        print(f"ERROR: Could not find '{CHECKPOINT_PATH}'. Run train.py first.")
        return

    print("=" * 65)
    print(f"Seed text: '{SEED_TEXT}'")
    print(f"Generation length: {GEN_LENGTH} characters per sample")
    print("=" * 65)

    # ── Generate at each temperature ──────────────────────────────────────────
    for tau in TEMPERATURES:
        print(f"\n─── Temperature τ = {tau} ───────────────────────────────────")
        if tau < 1.0:
            print("(More deterministic — exploits high-probability patterns)")
        elif tau == 1.0:
            print("(Balanced — samples from raw model probabilities)")
        else:
            print("(More creative — explores lower-probability characters)")
        print()

        text = generate(
            model       = model,
            seed_text   = SEED_TEXT,
            char2idx    = char2idx,
            idx2char    = idx2char,
            length      = GEN_LENGTH,
            temperature = tau,
            device      = device
        )
        print(text)
        print()

    # ── Reflection printed as comments ────────────────────────────────────────
    print("=" * 65)
    print("REFLECTION (connects to lecture concepts):")
    print("=" * 65)
    print("""
Sequence length effect:
  Longer sequences (100 vs 25) give the model more context, improving
  long-range coherence (e.g., maintaining a topic across a sentence).
  However, the gradient path grows, increasing vanishing gradient risk,
  and training time increases significantly.

Hidden size effect:
  Larger hidden size (256 vs 64) lets the model capture more complex
  character-level patterns, producing more fluent outputs. However it
  risks overfitting on small corpora and slows training.

Temperature effect:
  τ = 0.7 → sharpens softmax → repetitive but grammatical text.
  τ = 1.0 → raw probabilities → balanced creativity.
  τ = 1.2 → flattens distribution → diverse but noisier text.
  This directly implements the 'sampling loop' from lecture slides:
  the temperature dial trades exploration for exploitation.
""")


if __name__ == "__main__":
    main()
