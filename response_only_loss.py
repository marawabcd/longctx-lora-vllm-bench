"""Memory-efficient response-only causal LM loss slicing for large-vocabulary LLMs."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_response_only_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute causal LM cross-entropy only over trailing active response tokens.

    For models with large vocabularies (e.g., ~250k tokens) and long contexts (16K-32K),
    restricting LM-head projection via ``logits_to_keep`` reduces peak logits VRAM by >10x.
    """
    active_mask = labels != -100
    if not active_mask.any():
        return torch.zeros((), device=input_ids.device, dtype=torch.float32, requires_grad=True)

    # Identify earliest active target token across the batch
    active_positions = active_mask.nonzero(as_tuple=False)[:, 1]
    first_active = int(active_positions.min().item())
    seq_len = input_ids.size(1)
    # Include the token immediately preceding first_active for next-token shift
    keep_len = min(seq_len, (seq_len - first_active) + 1)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=keep_len,
        use_cache=False,
    )
    logits = outputs.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, seq_len - keep_len + 1 :].contiguous()

    return F.cross_entropy(
        logits.view(-1, logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
    )
