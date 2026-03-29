# Stormy

A GPT language model built from scratch in PyTorch. No frameworks, no magic — just raw transformer architecture, trained on real data.

## What is this?

Stormy is a decoder-only transformer (same architecture as GPT-2/3/4) implemented from first principles. Every component is written by hand:

- **Multi-head causal self-attention** with Flash Attention support
- **Transformer blocks** with residual connections and LayerNorm
- **BPE tokenization** via tiktoken (50k vocabulary)
- **Sharded data pipeline** that handles datasets of any size
- **Training loop** with gradient accumulation, mixed precision, warmup + cosine LR decay, and resumable checkpoints

## Project Structure

```
stormy/
├── model.py          # The GPT transformer (attention, MLP, blocks)
├── tokenizer.py      # BPE tokenizer wrapper (tiktoken/GPT-2 vocab)
├── config.py         # Model size presets and hyperparameters
├── prepare_data.py   # Download & tokenize datasets into binary shards
├── train.py          # Training loop with grad accumulation + mixed precision
├── generate.py       # Generate text from a trained checkpoint
├── chat.py           # Interactive terminal chat interface
└── data.py           # Legacy char-level data loader (v1)
```

## Quick Start

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Prepare data (TinyStories, ~2M short stories)
python prepare_data.py --source tinystories

# Train
python train.py --preset micro    # ~10M params, CPU-friendly
python train.py --preset small    # ~51M params, needs GPU
python train.py --preset medium   # ~350M params, needs good GPU

# Generate text
python generate.py --prompt "Once upon a time" --tokens 300 --temperature 0.8

# Interactive chat
python chat.py
```

## Model Presets

| Preset | Params | Layers | Heads | Embed | Context | Hardware |
|--------|--------|--------|-------|-------|---------|----------|
| micro  | ~10M   | 6      | 8     | 256   | 256     | CPU      |
| small  | ~51M   | 8      | 8     | 512   | 512     | GPU 8GB+ |
| medium | ~350M  | 24     | 16    | 1024  | 1024    | GPU 16GB+|

## Data Sources

```bash
python prepare_data.py --source tinystories    # 2M stories, fast
python prepare_data.py --source wikipedia      # English Wikipedia
python prepare_data.py --source text --file mydata.txt  # Your own text
```

## Training Features

- **Gradient accumulation** — simulate large batches on limited hardware
- **Mixed precision** (bfloat16/float16) — faster training on GPU
- **Cosine LR schedule** with linear warmup
- **Resumable** — `python train.py --resume checkpoints/stormy_step005000.pt`
- **Sharded data loading** — memory-mapped binary files, handles any dataset size

## Architecture

```
Input tokens → Token Embedding + Position Embedding
    ↓
N × Transformer Block:
    LayerNorm → Multi-Head Causal Self-Attention → Residual Add
    LayerNorm → MLP (expand 4x, GELU, contract) → Residual Add
    ↓
Final LayerNorm → Linear Head → Next Token Probabilities
```

## Roadmap

- [x] Character-level GPT (v1)
- [x] BPE tokenization
- [x] Sharded data pipeline
- [x] GPU training with mixed precision
- [ ] Instruction fine-tuning (SFT)
- [ ] DPO / self-improvement loop
- [ ] RoPE positional embeddings

## License

MIT
