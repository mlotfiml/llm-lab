import torch
import torch.nn.functional as F

from llmlab.model.gpt import GPT


@torch.no_grad
def generate(model: GPT, idx: torch.Tensor, max_new_tokens: int, max_seq_len: int) -> torch.Tensor:
    was_training = model.training

    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -max_seq_len:]
        logits, aux = model(idx_cond)  # B, T, C

        logits = logits[:, -1, :]  # B, C
        probs = F.softmax(logits, dim=-1)  # B, C
        idx_next = torch.multinomial(probs, num_samples=1)  # B, 1

        idx = torch.cat((idx, idx_next), dim=1)  # B, T+1

    model.train(was_training)

    return idx
