from gpt2 import GPTModel
from dataset import create_dataloader_v1
import torch
import torch.nn as nn
import tiktoken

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

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(tokens, tokenizer):
    decoded = tokenizer.decode(tokens.squeeze(0).tolist())
    return decoded

def generate_text_simple(model, idx, max_new_tokens, context_size):
    model.eval()
    x = idx
    for i in range(max_new_tokens):
        x = x[:, -context_size:]
        with torch.no_grad():
            logits = model(x)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        output_tokens = torch.argmax(probas, dim=-1)
        x = torch.cat((x, output_tokens.unsqueeze(0)), dim = -1)
    return x



def simple_loss_cal():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval() 
    inputs = torch.tensor([[16833, 3626, 6100], 
                            [40, 1107, 588]])

    targets = torch.tensor([[3626, 6100, 345 ], 
                            [1107, 588, 11311]])
    with torch.no_grad():
        output = model(inputs)
    probs = torch.softmax(output, dim=-1)
    token_ids = torch.argmax(probs, dim=-1, keepdim=True)
    print("Token IDs:\n", token_ids)
    text_idx = 0
    target_probas_1 = probs[text_idx, [0, 1, 2], targets[text_idx]]
    print("Text 1:", target_probas_1)
    text_idx = 1
    target_probas_2 = probs[text_idx, [0, 1, 2], targets[text_idx]]
    print("Text 2:", target_probas_2)
    log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
    print(log_probas)
    avg_log_probas = torch.mean(log_probas) * -1
    print(avg_log_probas)
    output_flatten = output.flatten(0, 1)
    targets_flatten = targets.flatten()
    loss = torch.nn.functional.cross_entropy(output_flatten, targets_flatten)
    print(loss)

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    output = model(input_batch)
    output_flatten = output.flatten(0, 1)
    targets_flatten = target_batch.flatten()
    loss = torch.nn.functional.cross_entropy(output_flatten, targets_flatten)
    return loss
    
def calc_loss_loader(data_loader, model, device, num_batches=None):
    if num_batches:
        n_iter = min(num_batches, len(data_loader))
    else:
        n_iter = len(data_loader)
    total_loss = 0
    for idx, data in enumerate(data_loader):
        if idx >= n_iter:
            break
        input_batch, target_batch = data[0], data[1]
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss
    return total_loss / n_iter

def simple_loss_cal():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    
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

def train_model_simple(model, train_loader, val_loader,
                    optimizer, device, num_epochs,
                    eval_freq, eval_iter, start_context, tokenizer):
    
    model.train()
    print(start_context)
    global_steps = 0
    for i in range(num_epochs):
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            
            if global_steps % eval_freq == 0:
                training_loss, val_loss = evaluate(model, train_loader, val_loader, eval_iter, device)
                print(f"Ep {global_steps % eval_freq+1} (Step {global_steps:06d}): "
                    f"Train loss {training_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )
            global_steps += 1
        generate_and_print_sample(model, tokenizer, device, start_context)

def evaluate(model, train_loader, val_loader, eval_iter, device):
    model.eval()
    training_loss = calc_loss_loader(train_loader, model, device, eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return training_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    max_new_tokens = 50
    context_size = model.position_embd.weight.shape[0]
    input = text_to_token_ids(start_context, tokenizer).to(device)
    output = generate_text_simple(model, input, max_new_tokens, context_size)
    text = token_ids_to_text(output, tokenizer)
    print(text.replace("\n", " "))
    model.train()

def training():
    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    model = GPTModel(GPT_CONFIG_124M)
    
    train_ratio = 0.9
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    split_idx = int(train_ratio * len(raw_text))
    training_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]

    training_set = create_dataloader_v1(
        training_text, batch_size=2, max_length=GPT_CONFIG_124M["context_length"], 
                    stride=GPT_CONFIG_124M["context_length"], shuffle=True, drop_last=True)
    val_set = create_dataloader_v1(
        val_text, batch_size=2, max_length=GPT_CONFIG_124M["context_length"], 
                    stride=GPT_CONFIG_124M["context_length"], shuffle=False, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004, weight_decay=0.1
    )
    num_epochs = 10
    eval_freq = 5
    eval_iter = 5
    start_context = "Every effort moves you"
    train_model_simple(model, training_set, val_set,
                        optimizer, device, num_epochs,
                        eval_freq, eval_iter, start_context, tokenizer)
    return model


def generate(model, idx, max_new_tokens, context_size,
            temperature=0.0, top_k=None, eos_id=None):
    model.eval()
    for i in range(max_new_tokens):
        idx = idx[:, -context_size:]
        with torch.no_grad():
            output = model(idx)
        output = output[:, -1, :]
        if top_k:
            topk_output, topk_position = torch.topk(output, top_k)
            output = torch.where(output < topk_output[:, -1], 
                        torch.tensor(float('-inf')),
                        output) 
        if temperature > 0:            
            output_softmax = torch.softmax(output / temperature, dim=-1)
            token = torch.multinomial(output_softmax, 1)
        else:
            token = torch.argmax(output, keepdim=True)

        if token == eos_id:
            break
        idx = torch.cat([idx, token], dim=-1)
    
    return idx


if __name__ == '__main__':
    tokenizer = tiktoken.get_encoding("gpt2")
    model = training()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    device = torch.device("cpu")
    model.to(device)

    token_ids = generate(
        model=model,
        idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
        max_new_tokens=15,
        context_size=GPT_CONFIG_124M["context_length"],
        top_k=25,
        temperature=1.4
    )
    print(token_ids_to_text(token_ids, tokenizer))

    torch.save(model.state_dict(), "model.pth")
    # model = GPTModel(GPT_CONFIG_124M)
    # model.load_state_dict(torch.load("model.pth", map_location=device))
    # model.eval()


