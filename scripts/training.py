from pathlib import Path

import structlog
import torch

from llmlab.config import DataConfig, RunConfig
from llmlab.data.data_loader import DataLoader
from llmlab.data.prepare import prepare_data
from llmlab.model.gpt import GPT
from llmlab.train.optim import build_optimizer
from llmlab.train.trainer import Trainer

logger = structlog.get_logger(__name__)

data_config = DataConfig.from_yaml(Path("configs/tinyshakespeare-char.yaml"))

metadata_path, corpus_metadata = prepare_data(
    corpus_path=str(data_config.corpus_path),
    train_pct=data_config.train_pct,
    output_folder=data_config.output_folder,
)

run_config = RunConfig.from_yaml(Path("configs/tinyshakespeare-char.yaml"))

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
trainer = Trainer(model, optimizer, data_loader, run_config.train, device)

logger.info("Training starting")
trainer.train()
logger.info("Training finished.")
