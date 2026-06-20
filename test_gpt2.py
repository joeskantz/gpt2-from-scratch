import torch
from gpt2 import GPTConfig, CausalSelfAttention

config = GPTConfig(n_embd=64, n_head=4, block_size=32, dropout=0.0)
attn = CausalSelfAttention(config)
attn.eval()
x = torch.randn(2, 16, 64)
out = attn(x)
assert out.shape == (2, 16, 64)
print("\nShape test passed")

# Causal property check
t = 8
x_modified = x.clone()
x_modified[:, t+1:, :] = torch.randn(2, 16 - (t+1), 64)
out_modified = attn(x_modified)
assert torch.allclose(out[:, :t+1, :], out_modified[:, :t+1, :], atol=1e-6)
print("Causal property test passed")