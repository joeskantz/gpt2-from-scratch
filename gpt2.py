import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    block_size: int = 1024 # max sequence length (1024 tokens)
    vocab_size: int = 50257 # GPT-2 BPE vocabulary
    n_layer: int = 12 # num transformer blocks
    n_head: int = 12 # num attention heads
    n_embed: int = 768 # embedding dimension
    dropout: float = 0.0 # nonzero for training, 0.0 for inference
    bias: bool = True # uses bias on Linear layers and LayerNorm


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        pass
    def forward(self, x):
        pass


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        pass
    def forward(self, x):
        pass


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        pass
    def forward(self, x):
        pass


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        pass
    def forward(self, idx, targets=None):
        pass


@classmethod
def from_pretrained(cls, model_type: str):
    pass


@torch.no_grad()
def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
    pass
