from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from llmlab.config import RunConfig
from llmlab.data.char_tokenizer import CharacterTokenizer
from llmlab.data.data_loader import DataLoader
from llmlab.data.prepare import SPLITS, Split, prepare_data

run_config = RunConfig.from_yaml(Path("configs/tinyshakespeare-char.yaml"))

if run_config.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(run_config.device)

# ------------
torch.manual_seed(run_config.random_seed)
metadata_path, corpus_metadata = prepare_data(
    corpus_path=str(run_config.data.corpus_path),
    train_pct=run_config.data.train_pct,
    output_folder=run_config.data.output_folder,
)


data_loader = DataLoader(
    metadata_path,
    batch_size=run_config.train.batch_size,
    block_size=run_config.data.seq_len,
    seed=run_config.random_seed,
)


def get_batch(split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = data_loader.get_batch(split)
    return x.to(device), y.to(device)


def gib(bytes_: int) -> float:
    return bytes_ / 1024**3


def print_memory_alloc():
    print("allocated:", gib(torch.cuda.memory_allocated()))
    print("reserved:", gib(torch.cuda.memory_reserved()))
    print("peak allocated:", gib(torch.cuda.max_memory_allocated()))
    print("peak reserved:", gib(torch.cuda.max_memory_reserved()))


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in SPLITS:
        losses = torch.zeros(run_config.train.eval_iters)
        for k in range(run_config.train.eval_iters):
            X, Y = get_batch(split)  # noqa: N806
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    tril: torch.Tensor

    def __init__(self, head_size: int) -> None:
        super().__init__()
        self.head_size = head_size

        self.key = nn.Linear(run_config.model.d_model, head_size)
        self.value = nn.Linear(run_config.model.d_model, head_size)
        self.query = nn.Linear(run_config.model.d_model, head_size)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(run_config.model.max_seq_len, run_config.model.max_seq_len)),
        )

        self.dropout = nn.Dropout(run_config.model.dropout)

    def forward(self, x: torch.Tensor):
        _, T, _ = x.shape  # noqa: N806

        k = self.key(x)
        q = self.query(x)

        wei = (q @ k.transpose(-2, -1)) * self.head_size ** (
            -0.5
        )  # (B, T, C ) @ (B, C, T) -> B, T, T
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    """Multiple attention heads in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, num_heads * head_size)
        self.dropout = nn.Dropout(run_config.model.dropout)

    def forward(self, x):
        head_output = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(head_output))
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embed: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(run_config.model.dropout),
        )

    def forward(self, x):
        return self.net(x)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stats_x = x.float()
        x_mean = stats_x.mean(-1, keepdim=True)
        x_var = stats_x.var(-1, keepdim=True, unbiased=False)

        x_norm = (stats_x - x_mean) / torch.sqrt(x_var + self.eps)
        out = self.gamma * x_norm + self.beta

        return out.to(dtype=x.dtype)


class Block(nn.Module):
    def __init__(self, n_embed: int, num_head: int):
        super().__init__()
        head_size = n_embed // num_head
        self.sa_heads = MultiHeadAttention(num_head, head_size)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa_heads(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x


class BigramLanugageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(
            corpus_metadata.vocab_size, run_config.model.d_model
        )
        self.position_embedding_table = nn.Embedding(
            run_config.model.max_seq_len, run_config.model.d_model
        )
        self.blocks = nn.Sequential(
            *[
                Block(run_config.model.d_model, num_head=run_config.model.n_head)
                for _ in range(run_config.model.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(run_config.model.d_model)
        self.lm_head = nn.Linear(run_config.model.d_model, corpus_metadata.vocab_size)
        # better init, not covered in the original GPT video, but important, will cover
        # in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape  # noqa: N806
        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)

        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape  # noqa: N806
            logits = logits.view((B * T), C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -run_config.model.max_seq_len :]
            logits, loss = self(idx_cond)  # B, T, C

            logits = logits[:, -1, :]  # B, C
            probs = F.softmax(logits, dim=-1)  # B, C
            idx_next = torch.multinomial(probs, num_samples=1)  # B, 1

            idx = torch.cat((idx, idx_next), dim=1)  # B, T+1

        return idx


print_memory_alloc()

model = BigramLanugageModel()
m = model.to(device)

print("After model to device.")
print_memory_alloc()

optimizer = torch.optim.AdamW(model.parameters(), lr=run_config.train.learning_rate)
print("After ADAMW.")
print_memory_alloc()

for iter in range(run_config.train.max_steps):
    if iter == 1:
        print("After 1 step training:.")
        print_memory_alloc()

    if iter % run_config.train.eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

tokenizer = CharacterTokenizer.from_json(metadata_path.parent / corpus_metadata.tokenizer_file)
# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(tokenizer.decode(m.generate(context, max_new_tokens=500)[0].tolist()))
