"""Temperature and nucleus (top-p) sampling for token generation."""

import torch
from torch import Tensor


def sample_token(logits: Tensor, temperature: float, top_p: float) -> int:
    """Applies temperature scaling then nucleus (top-p) filtering, returns
    a sampled token id. Deterministic given a fixed random seed — required
    for reproducible evaluation runs (SRS §8.4).

    Args:
        logits: Raw logits tensor of shape (vocab_size,).
        temperature: Scaling factor. 0.0 means greedy (argmax).
        top_p: Nucleus sampling threshold (0.0, 1.0].

    Returns:
        Sampled token ID as an integer.
    """
    # Greedy decoding when temperature is 0 (or very close to it)
    if temperature < 1e-8:
        return int(torch.argmax(logits).item())

    # Temperature scaling
    scaled_logits = logits / temperature

    # Convert to probabilities
    probs = torch.softmax(scaled_logits, dim=-1)

    # Top-p (nucleus) filtering
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # Shift right so that the first token above threshold is kept
    sorted_indices_to_remove = cumulative_probs - sorted_probs > top_p
    sorted_probs[sorted_indices_to_remove] = 0.0

    # Re-normalize
    sorted_probs = sorted_probs / sorted_probs.sum()

    # Sample from the filtered distribution
    sampled_index = torch.multinomial(sorted_probs, num_samples=1)
    token_id = sorted_indices[sampled_index].item()

    return int(token_id)
