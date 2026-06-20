import torch
from gpt2 import GPTConfig, CausalSelfAttention, MLP


def test_causal_self_attention():
    # config = GPTConfig(n_embd=64, n_head=4, block_size=32, dropout=0.0)
    config = GPTConfig()
    attn = CausalSelfAttention(config)
    attn.eval()
    B, T, C = 12, 64, 768
    x = torch.randn(B, T, C)
    out = attn(x)
    assert out.shape == (12, 64, 768), f"Causal self attention block - shape \
        mismatch. Expected ({B}, {T}, {C}), got {out.shape} instead."
    # Causal property check - modify inputs at positions t+1 and 
    # later - outputs at positions 0..t are unchanged
    t = 32
    x_modified = x.clone()
    x_modified[:, t+1:, :] = torch.randn(B, T - (t+1), C)
    out_modified = attn(x_modified)
    assert torch.allclose(out[:, :t+1, :], out_modified[:, :t+1, :], atol=1e-6), \
        "Causal property violated: changing future tokens affects past tokens"
    print("\nCausal Self Attention tests passed!")


def test_mlp():
    config = GPTConfig()
    mlp = MLP(config)
    mlp.eval()
    B, T, C = 12, 64, 768
    x = torch.randn(B, T, C)
    out = mlp(x)
    assert out.shape == (B, T, C), f"MLP Shape Violated. Expected ({B}, {T}, {C}), \
        got {out.shape} instead."
    # Position-wise property - changing one token shouldn't affect others
    t = 5
    x_modified = x.clone()
    x_modified[:, t, :] = torch.randn(B, C)
    out_modified = mlp(x_modified)
    # MLP is position-wise - changing t's input must not result in changed output at any other position
    for pos in range(T):
        if pos != t:
            assert torch.allclose(out[:, pos, :], out_modified[:, pos, :], atol=1e-6), \
                f"Position-wise property violated at position {pos}"
    print("MLP tests passed!")


test_causal_self_attention()
test_mlp()
