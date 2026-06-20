import torch
from gpt2 import GPTConfig, CausalSelfAttention

def test_causal_self_attention():
    # config = GPTConfig(n_embd=64, n_head=4, block_size=32, dropout=0.0)
    config = GPTConfig()
    attn = CausalSelfAttention(config)
    attn.eval()
    B, T, C = 12, 64, 768
    x = torch.randn(B, T, C)
    out = attn(x)
    assert out.shape == (12, 64, 768)
    print("\nShape test passed")

    # Causal property check - modify inputs at positions t+1 and 
    # later - outputs at positions 0..t are unchanged
    t = 32
    x_modified = x.clone()
    x_modified[:, t+1:, :] = torch.randn(B, T - (t+1), C)
    out_modified = attn(x_modified)
    assert torch.allclose(out[:, :t+1, :], out_modified[:, :t+1, :], atol=1e-6), \
        "Causal property violated: changing future tokens affects past tokens"
    print("Causal property test passed")

test_causal_self_attention()
