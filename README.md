# gpt2-from-scratch

A minimal, from-scratch PyTorch implementation of GPT-2 (124M). Every component, including causal self-attention, multi-head projections, position-wise MLP, pre-norm transformer blocks, learned positional embeddings, weight-tied LM head, is implemented by hand without `nn.Transformer` or `F.scaled_dot_product_attention`.

I verified this implementation against HuggingFace's reference: logits match within `1e-3` on random input, and greedy generation produces token-for-token identical output.

## What's implemented

- `CausalSelfAttention` - fused Q/K/V projection, multi-head reshape, causal masking, scaled dot-product attention, output projection
- `MLP` - the position-wise feedforward block with GELU (tanh approximation, matching GPT-2)
- `Block` - one attention sublayer and one MLP sublayer, each with pre-norm LayerNorm and a residual connection
- `GPT` - token and positional embeddings, stack of transformer blocks, final LayerNorm, weight-tied LM head, cross-entropy loss for training
- `from_pretrained` - loads real GPT-2 weights from HuggingFace, handling the Conv1D-to-Linear weight transpose and buffer filtering
- `generate` - autoregressive next-token generation with temperature and top-k sampling

Each component has a test verifying a structural property beyond just shape: causal masking for attention, position-wise independence for MLP, gradient flow for blocks, weight-tying and loss sanity for the full model, and logit-level parity with HuggingFace for `from_pretrained`.


## Setup

```bash
pip install -r requirements.txt
```

First run of the demo downloads GPT-2 weights (~500MB) via HuggingFace's cache.

## Running the demo

Fixed prompts, showing both greedy and top-k sampling:

```bash
python demo.py
```

Interactive prompt loop with adjustable settings:

```bash
python demo.py --interactive
```

Once inside interactive mode: enter a prompt to generate a completion, or use `/tokens N`, `/topk K`, `/seed N`, or `/quit`.

## Running tests

```bash
python test_gpt2.py
```

Verifies each component in isolation, then checks logit parity and greedy generation against HuggingFace's GPT-2.

### Helpful Resources

I found the following to be particularly useful when learning about transformers and attention:

- **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)** — Vaswani et al., 2017.
- **[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)** — Jay Alammar.
- **[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)** — Jay Alammar.
- **[Transformers, the tech behind LLMs (Chapter 5)](https://www.youtube.com/watch?v=wjZofJX0v4M)** — 3Blue1Brown.
- **[Attention in transformers, step-by-step (Chapter 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc)** — 3Blue1Brown.