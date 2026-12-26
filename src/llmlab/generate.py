import torch
import torch.nn.functional as F

from llmlab.config import GenerationConfig
from llmlab.model.gpt import GPT


@torch.no_grad
def generate(
    model: GPT, idx: torch.Tensor, generation_config: GenerationConfig, max_seq_len: int
) -> torch.Tensor:
    was_training = model.training

    model.eval()
    for _ in range(generation_config.max_new_tokens):
        idx_cond = idx[:, -max_seq_len:]
        logits, aux = model(idx_cond)  # B, T, C

        logits = logits[:, -1, :]  # B, C

        if generation_config.strategy == "greedy":
            idx_next = greedy(logits=logits)
        elif generation_config.strategy == "sample":
            idx_next = sample(logits, generation_config=generation_config)
        else:
            raise ValueError(
                f"Generation strategy must be greedy or sample. Got: {generation_config.strategy}."
            )

        idx = torch.cat((idx, idx_next), dim=1)  # B, T+1

    model.train(was_training)

    return idx


@torch.no_grad
def sample(logits: torch.Tensor, generation_config: GenerationConfig) -> torch.Tensor:
    filtered_logits = logits.clone()
    if generation_config.temperature is not None:
        filtered_logits = filtered_logits / generation_config.temperature

    if generation_config.top_k is not None:
        filtered_logits = apply_top_k_filtering(generation_config.top_k, filtered_logits)

    if generation_config.top_p is not None:
        filtered_logits = apply_top_p_filtering(generation_config.top_p, filtered_logits)
    probs = F.softmax(filtered_logits, dim=-1)  # B, C
    idx_next = torch.multinomial(probs, num_samples=1)  # B, 1

    return idx_next


def apply_top_p_filtering(top_p: float, filtered_logits: torch.Tensor):
    sorted_logits, indices_sorted = torch.sort(filtered_logits, dim=-1, descending=True)
    ordered_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(ordered_probs, dim=-1)

    sorted_remove_mask = cum_probs >= top_p
    sorted_remove_mask[..., 1:] = sorted_remove_mask[..., :-1].clone()
    sorted_remove_mask[..., 0] = False

    remove_mask = torch.zeros_like(sorted_remove_mask, dtype=torch.bool)
    remove_mask.scatter_(
        dim=-1,
        index=indices_sorted,
        src=sorted_remove_mask,
    )

    filtered_logits = filtered_logits.masked_fill(remove_mask, -torch.inf)
    return filtered_logits


def apply_top_k_filtering(top_k: int, filtered_logits: torch.Tensor):
    k = min(top_k, filtered_logits.shape[-1])
    _, topk_indices = torch.topk(filtered_logits, dim=-1, k=k)

    allowed_mask = torch.zeros_like(filtered_logits, dtype=torch.bool)
    allowed_mask.scatter_(dim=-1, index=topk_indices, value=True)

    filtered_logits = filtered_logits.masked_fill(~allowed_mask, -torch.inf)
    return filtered_logits


@torch.no_grad
def greedy(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=-1, keepdim=True)
