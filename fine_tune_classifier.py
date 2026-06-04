import torch
import torch.nn as nn
import tiktoken
import numpy as np
import sys
from pathlib import Path
import time

from fine_tune_classifier_dataset.dataset import data_loader
from gpt_download import download_and_load_gpt2
from gpt2 import GPTModel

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

def calc_accuracy_loader(data_loader, model, device, num_batches=10):
    model.eval()
    correct_cnt = 0
    total_example = 0
    for idx, data in enumerate(data_loader):
        if idx < num_batches:
            train_data, target = data[0].to(device), data[1].to(device)
            total_example += len(train_data)
            with torch.no_grad():
                logits = model(train_data)
                logits = logits[:, -1, :]
                prediction = torch.argmax(logits, -1)
                correct_pred = (prediction == target).sum().item()
                correct_cnt += correct_pred
        else:
            break
    model.train()
    return correct_cnt / total_example

def calc_loss_loader(data_loader, model, device, num_batches=None):
    if num_batches:
        n_iter = min(num_batches, len(data_loader))
    else:
        n_iter = len(data_loader)
    # model.to_device(device)
    total_loss = 0
    for idx, data in enumerate(data_loader):
        if idx >= n_iter:
            break
        input_data, target = data[0].to(device), data[1].to(device)
        logits = model(input_data)
        logits = logits[:, -1, :]
        loss = torch.nn.functional.cross_entropy(logits, target)
        total_loss += loss
    return total_loss / n_iter

def calc_loss_batch(train_batch, target_batch, model):
    logits = model(train_batch)
    logits = logits[:, -1, :]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

def evaluate(model, train_loader, val_loader, device, eval_iter=None):
    model.eval()
    with torch.no_grad():
        training_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return training_loss, val_loss

def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs, eval_freq, eval_iter):
    model.train()
    examples_seen = 0
    train_accs = []
    val_accs = []
    train_losses = []
    val_losses = []
    global_steps = 0
    for i in range(num_epochs):
        for idx, data in enumerate(train_loader):
            optimizer.zero_grad()
            input_batch = data[0].to(device)
            target_batch = data[1].to(device)
            loss = calc_loss_batch(input_batch, target_batch, model)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            if global_steps % eval_freq == 0:
                training_loss, val_loss = evaluate(model, train_loader, val_loader, device, eval_iter)
                print(f"Ep {global_steps % eval_freq} (Step {global_steps:06d}): "
                    f"Train loss {training_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )
                train_losses.append(training_loss)
                val_losses.append(val_loss)
            global_steps += 1
        train_acc = calc_accuracy_loader(train_loader, model, device, 5)
        val_acc = calc_accuracy_loader(val_loader, model, device, 5)
        print(f"Training accuracy: {train_acc*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_acc*100:.2f}%")
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    return train_losses, val_losses, train_accs, val_accs, examples_seen

def classify_review(
    text, model, tokenizer, device, max_length=None,
    pad_token_id=50256):
    model.eval()
    if max_length:
        text = text[:max_length]
    token_id = tokenizer.encode(text)
    input_token = torch.tensor(token_id).to(device)
    input_token = input_token.unsqueeze(0)

    logits = model(input_token)
    logits = logits[:, -1, :]
    output = torch.argmax(logits, dim=-1)
    return output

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
    # load_weights_into_gpt(gpt, params)

    # torch.manual_seed(123)

    tokenizer = tiktoken.get_encoding("gpt2")
    # for param in gpt.parameters():
    #     param.requires_grad = False

    torch.manual_seed(123)
    gpt.out_head = nn.Linear(NEW_CONFIG["emb_dim"], 2)
    gpt.to(device)

    for param in gpt.transformer_block[-1].parameters():
        param.requires_grad = True
    for param in gpt.layer_norm.parameters():
        param.requires_grad = True

    train_loader, val_loader, test_loader, max_length = data_loader()

    # torch.manual_seed(123)
    # train_accuracy = calc_accuracy_loader(
    #     train_loader, gpt, device, num_batches=10)
    # val_accuracy = calc_accuracy_loader(
    #     val_loader, gpt, device, num_batches=10)
    # test_accuracy = calc_accuracy_loader(
    #     test_loader, gpt, device, num_batches=10)

    # print(f"Training accuracy: {train_accuracy*100:.2f}%")
    # print(f"Validation accuracy: {val_accuracy*100:.2f}%")
    # print(f"Test accuracy: {test_accuracy*100:.2f}%")

    # with torch.no_grad():
    #     train_loss = calc_loss_loader(
    #         train_loader, gpt, device, num_batches=5)
    #     val_loss = calc_loss_loader(val_loader, gpt, device, num_batches=5)
    #     test_loss = calc_loss_loader(test_loader, gpt, device, num_batches=5)
    # print(f"Training loss: {train_loss:.3f}")
    # print(f"Validation loss: {val_loss:.3f}")
    # print(f"Test loss: {test_loss:.3f}")

    start_time = time.time()

    torch.manual_seed(123)

    optimizer = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)

    num_epochs = 5
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        gpt, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=50, eval_iter=5,
    )

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    text_1 = (
        "You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award."
    )
    print(classify_review(
        text_1, gpt, tokenizer, device, max_length=max_length
    ))

    text_2 = (
        "Hey, just wanted to check if we're still on"
        " for dinner tonight? Let me know!"
    )
    print(classify_review(
        text_2, gpt, tokenizer, device, max_length=max_length
    ))
    torch.save(gpt.state_dict(), "review_classifier.pth")


    model_state_dict = torch.load("review_classifier.pth", map_location=device)
    gpt.load_state_dict(model_state_dict)
    text_3 = (
        "FREE RING TONE just text ""POLYS"" to 87131. Then every week get a new tone. 0870737910216yrs only £1.50/wk."
    )
    print(classify_review(
        text_3, gpt, tokenizer, device, max_length=max_length
    ))

if __name__ == "__main__":
    main()