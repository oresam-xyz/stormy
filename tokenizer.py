# tokenizer.py
# Wraps tiktoken's GPT-2 BPE tokenizer.
#
# Why BPE instead of character-level?
#   Character-level: "hello" → [h, e, l, l, o]  (5 tokens)
#   BPE:             "hello" → [hello]           (1 token)
#
# BPE merges common character sequences into single tokens during training.
# This means the model sees more meaningful units ("the", "ing", "tion")
# rather than individual characters. The context window covers more text,
# and the model learns language structure faster.
#
# We use GPT-2's pre-trained BPE vocabulary (50,257 tokens) so we don't
# have to train the tokenizer ourselves.

import tiktoken


class Tokenizer:
    def __init__(self):
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab   # 50,257
        self.eot_token = self.enc.eot_token  # end-of-text token ID (used to separate documents)

    def encode(self, text: str) -> list[int]:
        """Convert text → list of token IDs."""
        return self.enc.encode_ordinary(text)

    def encode_with_eot(self, text: str) -> list[int]:
        """Encode text and append the end-of-text token (for document boundaries)."""
        return self.encode(text) + [self.eot_token]

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs → text."""
        return self.enc.decode(ids)

    def token_count(self, text: str) -> int:
        return len(self.encode(text))
