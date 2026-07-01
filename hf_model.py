from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained('gpt2')
for name, tensor in model.state_dict().items():
    print(f"{name}: {tuple(tensor.shape)}")