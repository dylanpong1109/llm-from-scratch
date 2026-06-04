from gpt_download import download_and_load_gpt2
from gpt2 import GPTModel
import torch
from training_and_evaluation import generate, text_to_token_ids, token_ids_to_text, calc_loss_loader
from dataset import create_dataloader_v1 
import tiktoken
import numpy as np

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    # "context_length": 1024, # Context length
    "context_length": 256,
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_layers": 12, # Number of layers
    "drop_rate": 0.1, # Dropout rate
    "qkv_bias": False # Query-Key-Value bias
}

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

def load_weights_into_gpt(gpt, params):
    gpt.position_embd.weight = assign(gpt.position_embd.weight, params['wpe'])
    gpt.token_embd.weight = assign(gpt.token_embd.weight, params['wte'])
    
    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.transformer_block[b].multihead.W_query.weight = assign(
            gpt.transformer_block[b].multihead.W_query.weight, q_w.T)
        gpt.transformer_block[b].multihead.W_keys.weight = assign(
            gpt.transformer_block[b].multihead.W_keys.weight, k_w.T)
        gpt.transformer_block[b].multihead.W_values.weight = assign(
            gpt.transformer_block[b].multihead.W_values.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.transformer_block[b].multihead.W_query.bias = assign(
            gpt.transformer_block[b].multihead.W_query.bias, q_b)
        gpt.transformer_block[b].multihead.W_keys.bias = assign(
            gpt.transformer_block[b].multihead.W_keys.bias, k_b)
        gpt.transformer_block[b].multihead.W_values.bias = assign(
            gpt.transformer_block[b].multihead.W_values.bias, v_b)

        gpt.transformer_block[b].multihead.out_proj.weight = assign(
            gpt.transformer_block[b].multihead.out_proj.weight, 
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.transformer_block[b].multihead.out_proj.bias = assign(
            gpt.transformer_block[b].multihead.out_proj.bias, 
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.transformer_block[b].feedforward.layers[0].weight = assign(
            gpt.transformer_block[b].feedforward.layers[0].weight, 
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.transformer_block[b].feedforward.layers[0].bias = assign(
            gpt.transformer_block[b].feedforward.layers[0].bias, 
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.transformer_block[b].feedforward.layers[2].weight = assign(
            gpt.transformer_block[b].feedforward.layers[2].weight, 
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.transformer_block[b].feedforward.layers[2].bias = assign(
            gpt.transformer_block[b].feedforward.layers[2].bias, 
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.transformer_block[b].layernorm1.scale = assign(
            gpt.transformer_block[b].layernorm1.scale, 
            params["blocks"][b]["ln_1"]["g"])
        gpt.transformer_block[b].layernorm1.shift = assign(
            gpt.transformer_block[b].layernorm1.shift, 
            params["blocks"][b]["ln_1"]["b"])
        gpt.transformer_block[b].layernorm2.scale = assign(
            gpt.transformer_block[b].layernorm2.scale, 
            params["blocks"][b]["ln_2"]["g"])
        gpt.transformer_block[b].layernorm2.shift = assign(
            gpt.transformer_block[b].layernorm2.shift, 
            params["blocks"][b]["ln_2"]["b"])

    gpt.layer_norm.scale = assign(gpt.layer_norm.scale, params["g"])
    gpt.layer_norm.shift = assign(gpt.layer_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])
    

def evaluation_verdict(model):
    torch.manual_seed(123)

    model.eval() 
    train_ratio = 0.9
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    split_idx = int(train_ratio * len(raw_text))
    training_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]

    training_set = create_dataloader_v1(
        training_text, batch_size=2, max_length=256, stride=256, shuffle=True)
    val_set = create_dataloader_v1(
        val_text, batch_size=2, max_length=256, stride=256, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    training_loss = calc_loss_loader(training_set, model, device)
    val_loss = calc_loss_loader(val_set, model, device)
    print("Training loss:", training_loss)
    print("Validation loss:", val_loss)


def main():
    settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")

    # Define model configurations in a dictionary for compactness
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    # Copy the base configuration and update with specific model settings
    model_name = "gpt2-small (124M)"  # Example model name
    NEW_CONFIG = GPT_CONFIG_124M.copy()
    NEW_CONFIG.update(model_configs[model_name])
    NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})

    gpt = GPTModel(NEW_CONFIG)
    gpt.eval()
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_weights_into_gpt(gpt, params)
    gpt.to(device)

    torch.manual_seed(123)

    tokenizer = tiktoken.get_encoding("gpt2")

    text_2 = (
    "Is the following text 'spam'? Answer with 'yes' or 'no':"
    " 'You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award.'"
    )
    token_ids = generate(
        model=gpt,
        idx=text_to_token_ids(text_2, tokenizer).to(device),
        max_new_tokens=25,
        context_size=NEW_CONFIG["context_length"],
        top_k=50,
        temperature=1.5
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))
    evaluation_verdict(gpt)

if __name__ == "__main__":
    main()