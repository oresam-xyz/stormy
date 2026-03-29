#!/usr/bin/env python3
# chat.py
# Talk to Stormy in the terminal.
# Type a prompt, Stormy continues it like a Shakespearean ghost.
# Commands: :temp 0.8  :tokens 200  :quit

import sys
import torch
from model import GPT
from config import GPTConfig

BANNER = """
╔══════════════════════════════════════════╗
║          ⚡  S T O R M Y  ⚡             ║
║      a baby shakespeare machine          ║
║  type a prompt. stormy will continue.   ║
║  :temp 0.8 | :tokens 200 | :quit        ║
╚══════════════════════════════════════════╝
"""

def load_model():
    checkpoint = torch.load("checkpoints/model.pt", map_location="cpu", weights_only=False)
    cfg = GPTConfig()
    for k, v in checkpoint["config"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = GPT(cfg, vocab_size=checkpoint["vocab_size"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["stoi"], checkpoint["itos"]


def generate(model, stoi, itos, prompt, max_tokens, temperature, top_k):
    # Encode prompt, fall back gracefully for unknown chars
    encoded = [stoi[c] for c in prompt if c in stoi]
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long)

    with torch.no_grad():
        result = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)

    full = ''.join([itos[i] for i in result[0].tolist()])
    return full[len(prompt):]  # return only the generated continuation


def main():
    print(BANNER)
    print("Loading Stormy...", end=" ", flush=True)
    model, stoi, itos = load_model()
    print("ready.\n")

    temperature = 0.8
    max_tokens = 200
    top_k = 40

    while True:
        try:
            prompt = input("\033[1;36mYou ›\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nFarewell.")
            break

        if not prompt:
            continue

        # Commands
        if prompt.startswith(":quit"):
            print("Farewell.")
            break
        if prompt.startswith(":temp"):
            try:
                temperature = float(prompt.split()[1])
                print(f"  temperature → {temperature}")
            except:
                print("  usage: :temp 0.8")
            continue
        if prompt.startswith(":tokens"):
            try:
                max_tokens = int(prompt.split()[1])
                print(f"  tokens → {max_tokens}")
            except:
                print("  usage: :tokens 200")
            continue

        print()
        print("\033[2m" + prompt + "\033[0m", end="", flush=True)  # dim the prompt
        continuation = generate(model, stoi, itos, prompt, max_tokens, temperature, top_k)
        print("\033[1;35m" + continuation + "\033[0m")  # purple for stormy's output
        print()


if __name__ == "__main__":
    main()
