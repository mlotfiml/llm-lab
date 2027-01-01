import argparse
import os
from pathlib import Path

import structlog
import torch
from torch.optim.adamw import AdamW

from llmlab.config import RunConfig
from llmlab.data.data_loader import DataLoader
from llmlab.model.gpt import GPT
from llmlab.train.optim import build_optimizer
from llmlab.train.trainer import Trainer


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/tinyshakespeare-char.yaml")
    p.add_argument("--metadata_path", type=str, default="data/20261125_testing/metadata.json")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--trace_dir", default="./traces/01_gpt")
    p.add_argument("--preload_mode", choices=["device", "cpu"], default=None)
    return p.parse_args()


def main():
    args = parse_arguments()

    logger = structlog.get_logger(__name__)
    logger.info("profiling_with_arguments", **vars(args))
    run_config = RunConfig.from_yaml(Path(args.config))
    metadata_path = Path(args.metadata_path)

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

    x_default, y_default = data_loader.get_batch("train")
    if args.preload_mode == "device":
        x_default, y_default = x_default.to(device), y_default.to(device)

    model = GPT(run_config.model).to(device)

    if args.compile:
        model = torch.compile(model)
    optimizer: AdamW = build_optimizer(model, run_config.train)
    trainer = Trainer(
        model,
        optimizer,
        data_loader,
        run_config.train,
        device,
        experiment_folder=Path(args.trace_dir),
    )

    def fn():
        if args.preload_mode == "device":
            x, y = x_default, y_default
        elif args.preload_mode == "cpu":
            with torch.profiler.record_function("host_to_device"):
                x, y = x_default.to(device), y_default.to(device)
        else:
            with torch.profiler.record_function("input_batch"):
                x, y = data_loader.get_batch("train")
            with torch.profiler.record_function("host_to_device"):
                x, y = x.to(device), y.to(device)

        with torch.profiler.record_function("train_step"):
            result = trainer._train_step(x, y)

        return result

    if args.warmup:
        for _ in range(3):
            fn()

        if device.type == "cuda":
            torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)

    compile_tag = "compile" if args.compile else "eager"
    warmup_tag = "warm" if args.warmup else "cold"

    tag = f"preload_{args.preload_mode}_{compile_tag}_{warmup_tag}"

    table_path = os.path.join(args.trace_dir, f"{tag}.txt")
    trace_path = os.path.join(args.trace_dir, f"{tag}.json")

    schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=schedule,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(5):
            fn()

            prof.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"saving traces ... {trace_path}")
    prof.export_chrome_trace(trace_path)

    with open(table_path, "w") as f:
        f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


if __name__ == "__main__":
    main()
