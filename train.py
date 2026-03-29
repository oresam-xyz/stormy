# train.py
# v2 training loop with:
#   - Binary shard data loading (memory-mapped, handles any dataset size)
#   - Gradient accumulation (simulate large batches without large GPU memory)
#   - Mixed precision training (bfloat16/float16 on GPU)
#   - Linear warmup + cosine LR decay
#   - Resume from checkpoint
#   - torch.compile support (PyTorch 2.0+)
#
# Usage:
#   python train.py                        # micro preset, new run
#   python train.py --preset small         # larger model
#   python train.py --resume checkpoints/stormy_step5000.pt

import os
import math
import time
import glob
import argparse
import numpy as np
import torch
from config import get_config
from model import GPT


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

class ShardedDataLoader:
    """
    Loads tokenized binary shards from disk.
    Each shard is a flat uint16 array of token IDs.
    We memory-map the files so the OS handles paging — works for any dataset size.
    """
    def __init__(self, data_dir: str, split: str, batch_size: int, context_length: int, device):
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = device

        pattern = os.path.join(data_dir, f"{split}_*.bin")
        self.shards = sorted(glob.glob(pattern))
        assert len(self.shards) > 0, (
            f"No {split} shards found in {data_dir}.\n"
            f"Run: python prepare_data.py --source tinystories"
        )

        print(f"  {split}: {len(self.shards)} shard(s) found")
        self._load_shard(0)
        self.shard_idx = 0

    def _load_shard(self, idx):
        data = np.memmap(self.shards[idx], dtype=np.uint16, mode='r')
        # Convert to int32 first (uint16 can't hold -1 for ignore_index)
        self.tokens = torch.from_numpy(data.astype(np.int32)).long()

        # Total number of complete (x, y) pairs in this shard
        self.n_batches = (len(self.tokens) - 1) // (self.batch_size * self.context_length)
        self.pos = 0

    def next_batch(self):
        B, T = self.batch_size, self.context_length
        buf = self.tokens[self.pos : self.pos + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T

        # Advance to next shard if needed
        if self.pos + B * T + 1 > len(self.tokens):
            self.shard_idx = (self.shard_idx + 1) % len(self.shards)
            self._load_shard(self.shard_idx)

        return x.to(self.device), y.to(self.device)


# ---------------------------------------------------------------------------
# LEARNING RATE SCHEDULE
# ---------------------------------------------------------------------------

def get_lr(step: int, cfg) -> float:
    """
    Linear warmup then cosine decay.
    Warmup: lr ramps from 0 → learning_rate over warmup_steps steps.
    Decay: lr follows cosine curve from learning_rate → learning_rate/10.
    """
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps

    decay_steps = cfg.max_steps - cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.learning_rate * 0.1 + cosine * cfg.learning_rate * 0.9


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------

def train(preset="micro", resume_from=None):
    cfg = get_config(preset)
    if resume_from:
        cfg.resume_from = resume_from

    torch.manual_seed(cfg.seed)

    # Device
    if cfg.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif cfg.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        if cfg.device != "cpu":
            print(f"Warning: '{cfg.device}' not available, falling back to CPU")
        device = torch.device("cpu")
        cfg.dtype = "float32"
        cfg.compile = False

    print(f"Device: {device} | dtype: {cfg.dtype} | compile: {cfg.compile}")

    # Mixed precision context
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.dtype]
    autocast_ctx = torch.autocast(device_type=device.type, dtype=ptdtype) if cfg.dtype != "float32" else torch.autocast(device_type=device.type, enabled=False)

    # Data
    print(f"\nLoading data from {cfg.data_dir}...")
    train_loader = ShardedDataLoader(cfg.data_dir, "train", cfg.batch_size, cfg.context_length, device)
    val_loader   = ShardedDataLoader(cfg.data_dir, "val",   cfg.batch_size, cfg.context_length, device)

    # Model
    model = GPT(cfg).to(device)

    start_step = 0
    if cfg.resume_from:
        print(f"Resuming from {cfg.resume_from}...")
        ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_step = ckpt["step"]
        print(f"  resumed at step {start_step}")

    if cfg.compile:
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    params = model.count_parameters() if not cfg.compile else sum(p.numel() for p in model.parameters())
    print(f"\nModel: {params:,} parameters")
    print(f"Preset: {preset} | layers={cfg.n_layers} heads={cfg.n_heads} embd={cfg.n_embd}")
    print(f"Effective batch: {cfg.batch_size * cfg.grad_accum_steps} ({cfg.batch_size} × {cfg.grad_accum_steps} grad accum)")
    print(f"Tokens/step: {cfg.batch_size * cfg.grad_accum_steps * cfg.context_length:,}")
    flops = model.estimate_flops_per_token() if not cfg.compile else "?"
    print(f"FLOPs/token (est): {flops}\n")

    # Optimizer
    # Separate parameters into two groups:
    # - Weight decay applies to weights (regularization)
    # - No weight decay for embeddings, biases, layernorm parameters
    decay_params     = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params  = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=cfg.learning_rate, betas=(0.9, 0.95), fused=device.type == "cuda",
    )

    if cfg.resume_from and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    scaler = torch.amp.GradScaler(device=device.type, enabled=(cfg.dtype == "float16"))

    # Training loop
    print("Starting training...\n")
    t0 = time.time()

    for step in range(start_step, cfg.max_steps):

        # --- Evaluation ---
        if step % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            model.eval()
            with torch.no_grad():
                train_losses, val_losses = [], []
                for _ in range(cfg.eval_steps):
                    x, y = train_loader.next_batch()
                    with autocast_ctx:
                        _, loss = model(x, y)
                    train_losses.append(loss.item())
                for _ in range(cfg.eval_steps):
                    x, y = val_loader.next_batch()
                    with autocast_ctx:
                        _, loss = model(x, y)
                    val_losses.append(loss.item())

            train_loss = sum(train_losses) / len(train_losses)
            val_loss   = sum(val_losses) / len(val_losses)
            elapsed = time.time() - t0
            tokens_seen = step * cfg.batch_size * cfg.grad_accum_steps * cfg.context_length
            print(
                f"step {step:6d}/{cfg.max_steps} | "
                f"train: {train_loss:.4f} | val: {val_loss:.4f} | "
                f"lr: {get_lr(step, cfg):.2e} | "
                f"tokens: {tokens_seen/1e6:.1f}M | "
                f"time: {elapsed/60:.1f}min"
            )
            model.train()

            # Save checkpoint
            raw_model = model._orig_mod if cfg.compile else model
            torch.save({
                "step": step,
                "model_state": raw_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": cfg.__dict__,
                "val_loss": val_loss,
            }, os.path.join(cfg.checkpoint_dir, f"{cfg.checkpoint_name}_step{step:06d}.pt"))

        # --- Forward + backward with gradient accumulation ---
        # Gradient accumulation: run N mini-batches, accumulate gradients,
        # then do ONE optimizer step. Equivalent to a batch N times larger.
        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(cfg.grad_accum_steps):
            x, y = train_loader.next_batch()
            with autocast_ctx:
                _, loss = model(x, y)
            loss = loss / cfg.grad_accum_steps  # normalize loss across accumulation steps
            accum_loss += loss.item()
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        # Update learning rate manually
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

    print(f"\nTotal training time: {(time.time() - t0) / 60:.1f} minutes")
    print(f"Final checkpoint saved to {cfg.checkpoint_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["micro", "small", "medium"], default="micro")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()
    train(preset=args.preset, resume_from=args.resume)
