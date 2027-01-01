import time
from pathlib import Path

import structlog
import torch

from llmlab.config import RunConfig
from llmlab.data.data_loader import DataLoader
from llmlab.model.gpt import GPT
from llmlab.train.optim import build_optimizer
from llmlab.train.trainer import Trainer

logger = structlog.get_logger(__name__)
run_config = RunConfig.from_yaml(Path("configs/tinyshakespeare-char.yaml"))
metadata_path = Path("data/20261125_testing/metadata.json")

data_loader = DataLoader(
    metadata_path,
    batch_size=run_config.train.batch_size,
    block_size=run_config.data.seq_len,
    seed=run_config.random_seed,
)


if run_config.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(run_config.device)

logger.info("device_selected", device=device)

model = GPT(run_config.model).to(device)
optimizer = build_optimizer(model, run_config.train)
trainer = Trainer(
    model,
    optimizer,
    data_loader,
    run_config.train,
    device,
    experiment_folder=Path("benchmarks"),
)

# warm up first; do not time these steps
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(device)

start = time.perf_counter()

N = 1000
batch_size = run_config.train.batch_size
seq_len = run_config.data.seq_len

logger.info("start_benchmarking")

for i in range(N):
    if i % 100 == 0:
        logger.info("benchmarking", iter=i)
    x, y = data_loader.get_batch("train")
    x, y = x.to(device), y.to(device)
    trainer._train_step(x, y)

torch.cuda.synchronize()
elapsed_s = time.perf_counter() - start
tokens_per_second = N * batch_size * seq_len / elapsed_s
step_ms = 1_000 * elapsed_s / N
peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3

logger.info(
    "benchmark_complete",
    device=device,
    steps=N,
    elapsed_s=elapsed_s,
    step_ms=step_ms,
    tokens_per_second=tokens_per_second,
    peak_allocated_gib=peak_allocated_gib,
    peak_reserved_gib=peak_reserved_gib,
    compile=False,
    **run_config.model_config,
)
