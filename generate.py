# generate.py
# Generate text from a trained Stormy checkpoint.
# Supports both v1 (char-level) and v2 (BPE) checkpoints.
#
# Usage:
#   python generate.py --prompt "Once upon a time" --tokens 300 --temperature 0.8

import argparse
import glob
import os
import torch
from model import GPT
from config import GPTConfig


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    cfg = GPTConfig()
    for k, v in ckpt["config"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Detect tokenizer type by what's in the checkpoint
    if "stoi" in ckpt:
        tokenizer = ("char", ckpt["stoi"], ckpt["itos"])
    else:
        from tokenizer import Tokenizer
        tokenizer = ("bpe", Tokenizer())

    return model, tokenizer


def encode(tokenizer, text):
    if tokenizer[0] == "char":
        stoi = tokenizer[1]
        return [stoi[c] for c in text if c in stoi]
    else:
        return tokenizer[1].encode(text)


def decode(tokenizer, ids):
    if tokenizer[0] == "char":
        itos = tokenizer[2]
        return ''.join([itos[i] for i in ids])
    else:
        return tokenizer[1].decode(ids)


def find_latest_checkpoint():
    checkpoints = sorted(glob.glob("checkpoints/*.pt"))
    if not checkpoints:
        return None
    return checkpoints[-1]


def generate(prompt="", max_new_tokens=300, temperature=0.8, top_k=40, checkpoint=None):
    if checkpoint is None or not os.path.exists(checkpoint):
        checkpoint = find_latest_checkpoint()
    if checkpoint is None:
        print("No checkpoints found. Train first: python train.py")
        return

    print(f"Loading {checkpoint}...")
    model, tokenizer = load_model(checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    encoded = encode(tokenizer, prompt) if prompt else [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    print(f"\n--- temperature={temperature} top_k={top_k} ---\n")
    print(prompt, end="", flush=True)

    with torch.no_grad():
        result = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)

    generated = decode(tokenizer, result[0].tolist())
    print(generated[len(prompt):])
    print("\n---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    generate(
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        checkpoint=args.checkpoint,
    )
