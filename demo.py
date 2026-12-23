"""
Demo script for GPT-2 from scratch.

Loads pretrained GPT-2 weights and generates text from a few prompts using
greedy decoding. Confirms the implementation runs end-to-end and produces
coherent output.

Usage:
    python demo.py     # Run scripted demo (default)
    python demo.py -i  # Run interactive prompt loop
"""

import argparse
import torch
from transformers import GPT2Tokenizer
from gpt2 import GPT


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 40, top_k: int = 1):
    """
    Encode a prompt, generate tokens, and decode back to text
    """
    # move inputs to the model's device (CUDA when available)
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(next(model.parameters()).device)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=top_k,
    )
    return tokenizer.decode(output[0])


def run_scripted_demo(model, tokenizer):
    """
    Run generation on a fixed set of prompts to show the model working.
    """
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


def run_interactive(model, tokenizer):
    """
    Interactive prompt loop — user enters prompts, model generates completions.
    """
    print("\n" + "=" * 70)
    print("\nInteractive mode. Enter a prompt to generate a completion.")
    print("Commands:")
    print("  /tokens N     set max_new_tokens (default 40)")
    print("  /topk K       set top_k (default 40; use 1 for greedy)")
    print("  /seed N       set random seed for reproducibility")
    print("  /quit         exit")
    print("=" * 70)

    max_new_tokens = 40
    top_k = 40

    while True:
        try:
            prompt = input("\nPrompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not prompt:
            continue
        # Handle slash commands
        if prompt.startswith("/"):
            parts = prompt.split()
            cmd = parts[0]
            if cmd == "/quit":
                print("Exiting.")
                break
            elif cmd == "/tokens" and len(parts) == 2 and parts[1].isdigit():
                max_new_tokens = int(parts[1])
                print(f"max_new_tokens set to {max_new_tokens}")
            elif cmd == "/topk" and len(parts) == 2 and parts[1].isdigit():
                top_k = int(parts[1])
                print(f"top_k set to {top_k}")
            elif cmd == "/seed" and len(parts) == 2 and parts[1].isdigit():
                torch.manual_seed(int(parts[1]))
                print(f"seed set to {parts[1]}")
            else:
                print(f"Unknown command: {prompt}")
            continue
        # Generate
        output = generate_text(model, tokenizer, prompt, max_new_tokens=max_new_tokens, top_k=top_k)
        generated = output[len(prompt):]
        print(f"Output: {prompt}\033[1m{generated}\033[0m")


def main():
    parser = argparse.ArgumentParser(description="GPT-2 from scratch demo")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Run interactive prompt loop instead of the scripted demo")
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Loading GPT-2 weights from HuggingFace...")
    model = GPT.from_pretrained('gpt2')
    model = model.to(device)
    model.eval()
    print("Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    if args.interactive:
        run_interactive(model, tokenizer)
    else:
        run_scripted_demo(model, tokenizer)


if __name__ == "__main__":
    main()