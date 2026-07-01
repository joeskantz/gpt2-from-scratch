"""
Demo script for GPT-2 from scratch.

Loads pretrained GPT-2 weights and generates text from a few prompts using
greedy decoding. Confirms the implementation runs end-to-end and produces
coherent output.
"""

import torch
from transformers import GPT2Tokenizer
from gpt2 import GPT


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 40, top_k: int = 1):
    """
    Encode a prompt, generate tokens, and decode back to text
    """
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=top_k,
    )
    return tokenizer.decode(output[0])


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Loading GPT-2 weights from HuggingFace...")
    model = GPT.from_pretrained('gpt2')
    model = model.to(device)
    model.eval()
    print("Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    prompts = [
        "The quick brown fox",
        "In the future, artificial intelligence will",
        "The best way to learn programming is",
        "Once upon a time, in a land far away,",
    ]

    print("\n" + "=" * 70)
    print("\nGenerating with greedy decoding (top_k=1)...")
    for prompt in prompts:
        print(f"\nPrompt: {prompt}")
        output = generate_text(model, tokenizer, prompt, max_new_tokens=20, top_k=1)
        # Highlight the generated portion by separating it from the prompt
        generated = output[len(prompt):]
        print(f"Output: {prompt}\033[1m{generated}\033[0m")

    print("\n" + "=" * 70)
    print("\nGenerating with top-k sampling (top_k=40) for variety")
    torch.manual_seed(42)  # reproducibility for the sampling demo
    for prompt in prompts[:2]:
        print(f"\nPrompt: {prompt}")
        output = generate_text(model, tokenizer, prompt, max_new_tokens=40, top_k=40)
        generated = output[len(prompt):]
        print(f"Output: {prompt}\033[1m{generated}\033[0m")


if __name__ == "__main__":
    main()