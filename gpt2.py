import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import GPT2LMHeadModel


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class GPTConfig:
    block_size: int = 1024 # max sequence length (1024 tokens)
    vocab_size: int = 50257 # GPT-2 BPE vocabulary
    n_layer: int = 12 # num transformer blocks
    n_head: int = 12 # num attention heads
    n_embd: int = 768 # embedding dimension
    dropout: float = 0.0 # nonzero for training, 0.0 for inference
    bias: bool = True # uses bias on Linear layers and LayerNorm


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention. Each token in the current sequence attends 
    to itself and all earlier tokens (never to later ones), yielding a context-aware 
    representation of each position.
    """
    def __init__(self, config: GPTConfig):
        super().__init__() # register as PyTorch module (params, state tracking, etc)
        assert config.n_embd % config.n_head == 0, "Embedding dim must be divisible by number of heads."
        self.config = config
        self.c_attn = nn.Linear(config.n_embd, 3*config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # boolean mask for upper triangle (excluding diagonal). 
        # initialized to max sequence len - sliced before applying during each forward pass
        mask = torch.triu(torch.ones((config.block_size, config.block_size)), diagonal=1).bool()
        # register_buffer registers in state dict, but isn't a learnable param (fixed, but still device-aware)
        self.register_buffer('mask', mask)
        self.head_dim = config.n_embd // config.n_head
        # save as direct attributes for easier references
        self.n_embd = config.n_embd
        self.n_head = config.n_head

    def forward(self, x):
        """
        x: tensor of shape (batch, seq_len, n_embd)
        Returns: tensor of shape (batch, seq_len, n_embd)

        Note: convention (B,T,C), where B=batch size, T=tokens
        or sequence len, C=channels or embedding/feature dim.
        """
        B, T, C = x.shape
        # compute query, key, value matrices
        c_attn = self.c_attn(x)
        # each of shape (batch, seq_len, n_embd)
        q = c_attn[:, :, :self.n_embd]
        k = c_attn[:, :, self.n_embd:2*self.n_embd]
        v = c_attn[:, :, 2*self.n_embd:]
        # (B, T, 768) --> (B, T, 12, 64): 12 subvectors, one per head, each one 64 dimensional
        # attention computation is batched matmul - last 2 dims must be the matrix dimensions, 
        # first 2 the batch dims, i.e. per head work with (B, n_head) as batch dims and 
        # (T, head_dim) as matrix dims --> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # apply causal mask, fitting the input sequence length
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
        # softmax over each row of the attention matrix
        attention_weights = torch.softmax(scores, dim=-1)
        # shape (B, n_head, T, head_dim)
        out = attention_weights @ v
        # view requires input to be contiguous - result of out.transpose(2,1) has 
        # shape (B, T, n_head, head_dim), which is correct but non-contiguous
        out = out.transpose(2, 1).contiguous().view(B, T, C)
        out = self.c_proj(out)
        return out


class MLP(nn.Module):
    """
    Position-wise feedforward network. Each token's representation is
    independently fed through, expanding to a larger hidden dimension
    before being projected back.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.c_fc = nn.Linear(config.n_embd, 4*config.n_embd, bias=config.bias)
        # matches GPT-2 implementation (to verify token-for-token)
        self.gelu = nn.GELU(approximate='tanh')
        # project back to n_embd dimensions
        self.c_proj = nn.Linear(4*config.n_embd, config.n_embd, bias=config.bias)

    def forward(self, x):
        """
        x: tensor of shape (batch, seq_len, n_embd)
        Returns: tensor of shape (batch, seq_len, n_embd)
        """
        # leading dims (B, T) pass through automatically - Linear/GELU broadcast 
        # over leading dims
        fc = self.c_fc(x)
        gelu = self.gelu(fc)
        c_proj = self.c_proj(gelu)
        return c_proj


class Block(nn.Module):
    """
    Single transformer block, i.e. one causal self-attention sublayer
    followed by one MLP sublayer, each of which is wrapped with layer
    normalization and a residual connection.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        # separate LayerNorms - one before attention layer, one before MLP layer
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        """
        x: tensor of shape (batch, seq_len, n_embd)
        Returns: tensor of shape (batch, seq_len, n_embd)
        """
        # normalize --> attention layer --> update input
        # note: pre-norm used (GPT-2/modern transformers), i.e. normalize before 
        # the sublayer and then add the residual
        # do not use the in-place addition operator - autograd needs the original x for backpropagation
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    Full GPT-2 decoder-only transformer. Maps a sequence of token IDs to
    a sequence of next-token logits over the model's vocabulary. Composed
    of token and positional embeddings, stack of transformer blocks, final 
    normalization, and a language modeling (LM) head.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            # token embedding (maps integer token IDs to embd vectors)
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # positional embedding (maps position indices to vectors - GPT-2 uses learned pos embeddings)
            wpe = nn.Embedding(config.block_size, config.n_embd),
            # applied after embedding lookup
            drop = nn.Dropout(config.dropout),
            # stack of transformer blocks (h for "hidden layers")
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # final LayerNorm applied after the last block, before the LM head (not all transformers have this)
            ln_f = nn.LayerNorm(config.n_embd)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # weight tying, i.e. share weight matrices (saved ~40M params, what HuggingFace's checkpoint expects)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        """
        Args: 
            idx: tensor of token IDs, shape (batch, seq_len)
            targets (optional): tensor of target token IDs for computing loss
        Returns:
            logits: tensor of shape (batch, seq_len, vocab_size)
            loss: scalar tensor if target provided, else None
        """
        # batch/sequence length
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} > block size {self.config.block_size}."
        # position indices must live on the same device as the input
        positions = torch.arange(T, device=idx.device)
        pos_emb = self.transformer.wpe(positions) # output shape (T, n_embd)
        tok_emb = self.transformer.wte(idx) # output shape (B, T, n_embd)
        # broadcasting handles missing batch dimension. output shape (B, T, n_embd)
        x = pos_emb + tok_emb 
        # apply dropout
        x = self.transformer.drop(x)
        # run through all Attention/MLP blocks
        # unavoidable python loop - no way to parallelize across blocks
        for block in self.transformer.h:
            # take curr x, flow through block, update result back to x
            x = block(x)
        # apply final LayerNorm
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            # flatten from (B,T,C) to (B*T,C)
            logits_flat = logits.view(logits.shape[0]*logits.shape[1], self.config.vocab_size)
            # flatten from (B,T) to (B*T)
            targets_flat = targets.view(targets.shape[0]*targets.shape[1])
            loss = F.cross_entropy(logits_flat, targets_flat)
        # TODO: if running inference (no targets), only compute logits for previous position to
        # save time during generation
        return (logits, loss)


    @classmethod
    def from_pretrained(cls, model_type: str):
        """
        Construct GPT model, load pretrained weights from HuggingFace's GPT-2
        Args:
            model_type: identifier for the pretrained variant to load
        Returns: 
            GPT instance with initialized weights
        """
        # recall: @classmethod is used to define a method that is bound to the class
        # itself rather than a specific instance
        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),
        }
        # accept any model size as published by HuggingFace 
        config_args = config_args[model_type]
        # same values for all GPT-2 sizes
        config_args["vocab_size"] = 50257
        config_args["block_size"] = 1024
        config_args["bias"] = True
        config = GPTConfig(**config_args)
        # instantiate a new GPT (cls is the GPT class)
        model = cls(config)
        # load GPT2 weights from HuggingFace
        hf_model = GPT2LMHeadModel.from_pretrained(model_type)
        sd = model.state_dict()
        hf_sd = hf_model.state_dict()
        # projection-like layers inside each block use Conv1D in HF - stored as (in, out)
        # instead of (out, in) matching nn.Linear - must account for this
        transpose_suffixes = (
            ".attn.c_attn.weight",
            ".attn.c_proj.weight",
            ".mlp.c_fc.weight",
            ".mlp.c_proj.weight"
        )
        # filter out buffers that aren't needed
        skip_suffixes = (
            ".attn.bias",
            ".attn.masked_bias"
        )
        keys = [k for k in sd.keys() if not k.endswith(".mask")]
        hf_keys = [k for k in hf_sd.keys() if not any(k.endswith(skip) for skip in skip_suffixes)]
        # verify keys match after filtering
        assert set(hf_keys) == set(keys), f"Key mismatch: hf_keys == {set(hf_keys)}\n\nsd_keys == {set(keys)}"
        for key in hf_keys:
            if key.endswith(transpose_suffixes):
                # after transposing HF tensor, shape must match
                assert sd[key].shape == hf_sd[key].shape[::-1], \
                    f"Transpose shape mismatch on {key}: model {sd[key].shape}, HF {hf_sd[key].shape}"
                # prevent gradient tracking - this is not a training step, so autograd shouldn't track it
                with torch.no_grad():
                    # copy in place
                    sd[key].copy_(hf_sd[key].t())
            else:
                # direct copy - shape must match
                assert sd[key].shape == hf_sd[key].shape, \
                    f"Direct copy shape mismatch on {key}: model {sd[key].shape}, HF {hf_sd[key].shape}"
                with torch.no_grad():
                    sd[key].copy_(hf_sd[key])
        return model

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """
        Autoregressive generation. Given the current sequence, repeatedly 
        predicts the next token and appends it.

        Args:
            idx: tensor of prompt token IDs, shape (batch, seq_len)
            max_new_tokens: num tokens to generate
            temperature: scale logits before sampling (lower = more deterministic)
            top_k (Optional): restricts sampling to the top-k most likely tokens
        Returns:
            tensor of shape (batch, seq_len + max_new_tokens)
        """
        # recall: torch.no_grad() disables gradient tracking for the entire method (inference)
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
