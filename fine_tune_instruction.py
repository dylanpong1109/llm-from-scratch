import time
import torch
import tiktoken
import numpy as np
from fine_tune_instruction_dataset.dataset import data_loader
from fine_tune_instruction_dataset.dataset import format_input
from training_and_evaluation import generate, text_to_token_ids, token_ids_to_text, calc_loss_loader, train_model_simple
from gpt_download import download_and_load_gpt2
from gpt2 import GPTModel
import json
import re

GPT_CONFIG_355M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "drop_rate": 0.0, # Dropout rate
    "qkv_bias": True # Query-key-value bias
}

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    # "context_length": 1024, # Context length
    "context_length": 1024,
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_layers": 12, # Number of layers
    "drop_rate": 0.0, # Dropout rate
    "qkv_bias": True # Query-Key-Value bias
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

def generate_test_set_response(model, test_data, tokenizer, device):

    for idx, test_dict in enumerate(test_data):
        
        input_text = format_input(test_dict)
        output_text = test_dict['output']
        token_ids = generate(
            model=model,
            idx=text_to_token_ids(input_text, tokenizer).to(device),
            max_new_tokens=35,
            # context_size=GPT_CONFIG_355M["context_length"],
            context_size=GPT_CONFIG_124M["context_length"],
            eos_id=50256,
        )
        generated_text = token_ids_to_text(token_ids, tokenizer)
        model_response = generated_text.split("### Response:")[-1].strip()
        test_data[idx]['model_response'] = model_response
    
    with open("./fine_tune_instruction_dataset/instruction-data-with-response.json", "w") as file:
        json.dump(test_data, file, indent=4)


def main():
    settings, params = download_and_load_gpt2(model_size="355M", models_dir="gpt2")

    # Define model configurations in a dictionary for compactness
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    # Copy the base configuration and update with specific model settings
    model_name = "gpt2-medium (355M)"  # Example model name
    NEW_CONFIG = GPT_CONFIG_355M.copy()
    NEW_CONFIG.update(model_configs[model_name])
    # NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})

    model = GPTModel(NEW_CONFIG)
    load_weights_into_gpt(model, params)
    model.eval()
    tokenizer = tiktoken.get_encoding("gpt2")

    train_loader, val_loader, test_data, val_data_0 = data_loader()
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_text = format_input(val_data_0)
    model.to(device)
    # token_ids = generate(
    #     model=model,
    #     idx=text_to_token_ids(input_text, tokenizer).to(device),
    #     max_new_tokens=35,
    #     # context_size=GPT_CONFIG_355M["context_length"],
    #     context_size=GPT_CONFIG_124M["context_length"],
    #     eos_id=50256,
    # )
    # generated_text = token_ids_to_text(token_ids, tokenizer)
    # print(generated_text)
    # response_text = generated_text[len(input_text):].strip()
    # print(response_text)

    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, 5)
        val_loss = calc_loss_loader(val_loader, model, device, 5)

    start_time = time.time()
    model.to(device)
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.00005, weight_decay=0.1
    )
    num_epochs = 2
    eval_freq = 5
    eval_iter = 5

    train_model_simple(model, train_loader, val_loader,
                    optimizer, device, num_epochs,
                    eval_freq, eval_iter, input_text, tokenizer)
    
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=35,
        # context_size=GPT_CONFIG_355M["context_length"],
        context_size=GPT_CONFIG_124M["context_length"],
        eos_id=50256,
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)

    generate_test_set_response(model, test_data, tokenizer, device)

    file_name = f"{re.sub(r'[ ()]', '', model_name) }-sft.pth"
    torch.save(model.state_dict(), file_name)
    print(f"Model saved as {file_name}")

if __name__=="__main__":
    
    main()