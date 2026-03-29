# data.py
# Handles loading text data and converting it to numbers the model can process.
#
# We use CHARACTER-LEVEL tokenization here (simplest possible approach):
#   - vocabulary = every unique character in the training file
#   - each character maps to a unique integer (token ID)
#
# e.g. "hello" → [32, 21, 38, 38, 41]  (numbers depend on your data)
#
# More advanced models use Byte-Pair Encoding (BPE) to tokenize at the
# sub-word level (tiktoken, sentencepiece) — but char-level is perfect for learning.

import os
import torch
import urllib.request


SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_shakespeare(path="data/input.txt"):
    """Download the tiny Shakespeare dataset if not already present."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"Downloading Shakespeare dataset to {path}...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        print("Done.")
    else:
        print(f"Dataset already exists at {path}")


class CharDataset:
    """
    Loads a text file and prepares training/validation tensors.

    Returns random (input, target) pairs where:
      input  = sequence of token IDs, length = context_length
      target = same sequence shifted by 1 (what comes NEXT at each position)

    Example with context_length=5 and text "hello world":
      input:  [h, e, l, l, o]  →  [32, 21, 38, 38, 41]
      target: [e, l, l, o, ' '] → [21, 38, 38, 41, 0]
    """

    def __init__(self, cfg):
        self.cfg = cfg

        with open(cfg.data_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Build vocabulary: sorted list of all unique characters
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        print(f"Vocabulary: {self.vocab_size} unique characters")
        print(f"Sample chars: {chars[:20]}")

        # Create lookup tables: character ↔ integer
        self.stoi = {ch: i for i, ch in enumerate(chars)}  # string to int
        self.itos = {i: ch for i, ch in enumerate(chars)}  # int to string

        # Encode entire dataset as a 1D tensor of token IDs
        data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        print(f"Total tokens: {len(data):,}")

        # Split into train and validation
        split = int(cfg.train_split * len(data))
        self.train_data = data[:split]
        self.val_data = data[split:]
        print(f"Train tokens: {len(self.train_data):,} | Val tokens: {len(self.val_data):,}")

    def get_batch(self, split, device):
        """
        Sample a random batch of (input, target) sequences.
        split: "train" or "val"
        """
        data = self.train_data if split == "train" else self.val_data

        # Pick random starting positions
        starts = torch.randint(len(data) - self.cfg.context_length, (self.cfg.batch_size,))

        # Stack sequences into a batch
        x = torch.stack([data[i : i + self.cfg.context_length] for i in starts])
        y = torch.stack([data[i+1 : i + self.cfg.context_length + 1] for i in starts])

        return x.to(device), y.to(device)

    def encode(self, text):
        """Convert a string to a list of token IDs."""
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        """Convert a list of token IDs back to a string."""
        return ''.join([self.itos[i] for i in ids])
