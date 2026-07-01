import torch, math
from gpt2 import GPTConfig, CausalSelfAttention, MLP, Block, GPT


config = GPTConfig()
B, T, C = 12, 64, 768


def test_causal_self_attention():
    attn = CausalSelfAttention(config)
    attn.eval()
    x = torch.randn(B, T, C)
    out = attn(x)
    assert out.shape == (B, T, C), f"Causal self attention block - shape \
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
    mlp = MLP(config)
    mlp.eval()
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


def test_block():
    block = Block(config)
    block.eval()
    x = torch.randn(B, T, C)
    out = block(x)
    assert out.shape == (B, T, C), f"Block test failed - expected {(B, T, C)}, got {out.shape}"
    # Gradient flow check: residuals should let gradients flow back to the input
    x = torch.randn(B, T, C, requires_grad=True)
    out = block(x)
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0, "Block test failed - no gradient flow"
    print("Block tests passed!")


def test_gpt_forward():
    smaller_config = GPTConfig(block_size=64, vocab_size=1000, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = GPT(smaller_config)
    model.eval()
    B_test, T_test = 2, 16
    idx = torch.randint(0, smaller_config.vocab_size, (B_test, T_test))
    logits, loss = model(idx)
    expected_shape = (B_test, T_test, smaller_config.vocab_size)
    assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape} instead."
    assert loss is None
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr(), "Weight tying not set up correctly"
    print("Initial GPT forward tests passed (no targets)")


def test_gpt_loss():
    smaller_config = GPTConfig(block_size=64, vocab_size=1000, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = GPT(smaller_config)
    model.eval()
    B_test, T_test = 2, 16
    idx = torch.randint(0, smaller_config.vocab_size, (B_test, T_test))
    targets = torch.randint(0, smaller_config.vocab_size, (B_test, T_test))
    logits, loss = model(idx, targets)
    expected_shape = (B_test, T_test, smaller_config.vocab_size)
    assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"
    assert loss is not None and loss.dim() == 0, "Loss should be a scalar tensor"
    # Untrained model produces approximately uniform predictions, i.e. prob at each token ~1/V
    # where V=vocab_size, so loss == -ln(1/V) == log(V) ~ 6.9
    expected = math.log(smaller_config.vocab_size)
    assert abs(loss.item() - expected) < 2.0, f"Loss {loss.item():.2f} is outside reasonable range (expected ~{expected:.2f})"
    print(f"GPT loss test passed, loss == {loss.item():.2f}")


def test_from_pretrained():
    from transformers import GPT2LMHeadModel
    model = GPT.from_pretrained('gpt2')
    model.eval()
    hf_model = GPT2LMHeadModel.from_pretrained('gpt2')
    hf_model.eval()
    torch.manual_seed(42)
    idx = torch.randint(0, 50257, (1, 32))
    with torch.no_grad():
        my_logits, _ = model(idx)
        hf_logits = hf_model(idx).logits
    max_diff = (my_logits - hf_logits).abs().max().item()
    print(f"Max logit diff: {max_diff:.2e}")
    assert max_diff < 1e-3, f"Logits differ by {max_diff}, expected < 1e-3"
    print("from_pretrained passed")


def test_generate():
    from transformers import GPT2Tokenizer, GPT2LMHeadModel
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    my_model = GPT.from_pretrained('gpt2')
    my_model.eval()
    hf_model = GPT2LMHeadModel.from_pretrained('gpt2')
    hf_model.eval()
    prompt = "The quick brown fox"
    input_ids = tokenizer.encode(prompt, return_tensors='pt')    
    my_output = my_model.generate(input_ids, max_new_tokens=20, temperature=1.0, top_k=1)
    hf_output = hf_model.generate(
        input_ids, max_new_tokens=20, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    assert torch.equal(my_output, hf_output), \
        f"Outputs differ:\nMine: {tokenizer.decode(my_output[0])}\nHF:   {tokenizer.decode(hf_output[0])}"
    print(f"Generated: {tokenizer.decode(my_output[0])}")
    print("generate passed")


if __name__ == "__main__":
    test_causal_self_attention()
    test_mlp()
    test_block()
    test_gpt_forward()
    test_gpt_loss()
    test_from_pretrained()
    test_generate()