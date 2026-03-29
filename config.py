# config.py
# Model size presets and training hyperparameters.
#
# Size guide (approximate, with BPE vocab of 50,257):
#   micro   ~  10M params  — trains on CPU, fast experiments
#   small   ~  85M params  — needs GPU, ~GPT-2 small territory
#   medium  ~ 350M params  — needs good GPU, GPT-2 medium territory
#
# Rule of thumb: you need ~20x the model's parameter count in tokens
# for a good pretrain (Chinchilla scaling law).
# e.g. 10M model → ~200M tokens minimum for decent results.


class GPTConfig:
    # --- Preset: "micro" (default, CPU-friendly) ---
    context_length = 512
    n_embd        = 256
    n_heads        = 8        # n_embd must be divisible by n_heads
    n_layers       = 6
    dropout        = 0.0      # 0.0 for pretraining (dropout hurts large-scale pretraining)

    # --- Training ---
    batch_size           = 16    # sequences per forward pass
    grad_accum_steps     = 8     # simulate batch_size * grad_accum_steps = 128 effective batch
    learning_rate        = 6e-4
    max_steps            = 10000
    warmup_steps         = 200   # linearly ramp LR from 0 → learning_rate over this many steps
    eval_interval        = 500
    eval_steps           = 20
    grad_clip            = 1.0

    # --- Data ---
    data_dir     = "data/processed"
    vocab_size   = 50304   # GPT-2 vocab (50,257) rounded up to nearest multiple of 64
                           # (padding vocab slightly improves GPU efficiency)

    # --- System ---
    device    = "cuda"     # "cuda", "mps" (Apple Silicon), or "cpu"
    dtype     = "float32"  # "float32" for CPU; "bfloat16" or "float16" for GPU
    compile   = False      # torch.compile — big speedup on GPU (PyTorch 2.0+), skip on CPU
    seed      = 1337

    # Checkpoint
    checkpoint_dir  = "checkpoints"
    checkpoint_name = "stormy"    # saves as stormy_step1000.pt etc.
    resume_from     = None        # path to checkpoint to resume from, or None


# --- Preset configs ---
# Override GPTConfig defaults for different sizes.

PRESETS = {
    "micro": dict(
        # ~10M params. Fast on any hardware.
        context_length=256, n_embd=256, n_heads=8, n_layers=6,
        batch_size=32, grad_accum_steps=4, learning_rate=6e-4,
        eval_interval=100, device="cpu",
    ),
    "small": dict(
        # ~51M params. RX 6600 (8GB VRAM) friendly.
        context_length=512, n_embd=512, n_heads=8, n_layers=8,
        batch_size=4, grad_accum_steps=32, learning_rate=3e-4,
        dtype="bfloat16", compile=False,
    ),
    "medium": dict(
        # ~350M params. GPT-2 medium territory. Needs a good GPU (16GB+).
        context_length=1024, n_embd=1024, n_heads=16, n_layers=24,
        batch_size=16, grad_accum_steps=16, learning_rate=1e-4,
        dtype="bfloat16", compile=True,
    ),
}


def get_config(preset: str = "micro", **overrides) -> GPTConfig:
    cfg = GPTConfig()
    if preset in PRESETS:
        for k, v in PRESETS[preset].items():
            setattr(cfg, k, v)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
