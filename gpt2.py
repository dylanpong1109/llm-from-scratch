import torch
import torch.nn as nn
import tiktoken

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_layers": 12, # Number of layers
    "drop_rate": 0.1, # Dropout rate
    "qkv_bias": False # Query-Key-Value bias
}

## copy from multi_attention.py
## ===============================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, in_dim, d_out, context_length,
                dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads_dim = d_out // num_heads
        self.num_heads = num_heads
        self.W_query = nn.Linear(in_dim, d_out, qkv_bias)
        self.W_keys = nn.Linear(in_dim, d_out, qkv_bias)
        self.W_values = nn.Linear(in_dim, d_out, qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_out, d_out)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, 
                    context_length), diagonal=1))

    def forward(self, batch):
        n_batch, n_tokens, embed_dim = batch.shape
        query = self.W_query(batch)
        keys = self.W_keys(batch)
        values = self.W_values(batch)
        
        query = query.view(n_batch, n_tokens, self.num_heads, self.heads_dim).transpose(1, 2)
        keys = keys.view(n_batch, n_tokens, self.num_heads, self.heads_dim).transpose(1, 2)
        attn_score = query @ keys.transpose(2, 3)

        masked = attn_score.masked_fill(self.mask.bool()[:n_tokens, :n_tokens], -torch.inf)
        attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, -1)
        attn_weights = self.dropout(attn_weights)

        values = values.view(n_batch, n_tokens, self.num_heads, self.heads_dim).transpose(1, 2)
        context_vec = (attn_weights @ values).transpose(1, 2)
        
        context_vec = context_vec.contiguous().view(n_batch, n_tokens, self.num_heads * self.heads_dim)
        context_vec = self.out_proj(context_vec)
        return context_vec

## ===============================================================

## copy from transformer_block.py
## ===============================================================
class LayerNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5) -> None:
        super().__init__()
        self.eps = eps        
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    
    def forward(self, x):
        x_mean = x.mean(dim=-1, keepdim=True)
        x_var = x.var(dim=-1, unbiased=False, keepdim=True)
        x = (x - x_mean) / torch.sqrt(x_var + self.eps)
        return self.scale * x + self.shift

class GELU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
    
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))

class FeedForward(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.embd = cfg['emb_dim']
        self.layers = nn.Sequential(
            nn.Linear(self.embd, self.embd * 4),
            GELU(),
            nn.Linear(self.embd * 4, self.embd)
        )
    
    def forward(self, x):
        return self.layers(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.layernorm1 = LayerNorm(cfg['emb_dim'])
        self.multihead = MultiHeadAttention(cfg['emb_dim'], cfg['emb_dim'], cfg['context_length'], 
                            cfg['drop_rate'], cfg['n_heads'], cfg['qkv_bias'])
        self.layernorm2 = LayerNorm(cfg['emb_dim'])
        self.dropout = nn.Dropout(cfg['drop_rate'])
        self.feedforward = FeedForward(cfg)

    def forward(self, x):
        shortcut = x
        x = self.layernorm1(x)
        x = self.multihead(x)
        x = self.dropout(x)
        x = shortcut + x
        shortcut = x
        x = self.layernorm2(x)
        x = self.feedforward(x)
        x = self.dropout(x)
        x = shortcut + x
        return x

## ===============================================================

class GPTModel(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.token_embd = torch.nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])        
        self.position_embd = torch.nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.dropout_block = nn.Dropout(cfg['drop_rate'])
        self.layer_norm = LayerNorm(cfg["emb_dim"])
        self.transformer_block = nn.Sequential(
                *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, input):
        n_batch, n_length = input.shape
        token_embd = self.token_embd(input)
        ## Torch tensor inside models default to load to cpu,
        ## as model.to(device) only move parameters and buffers to gpu
        ## need specific device=input.device otherwise errors occur
        pos_ids = torch.arange(n_length, device=input.device)  
        position_embd = self.position_embd(pos_ids)
        x = token_embd + position_embd
        x = self.dropout_block(x)
        x = self.transformer_block(x)
        x = self.layer_norm(x)
        output = self.out_head(x)
        return output

def size_estimation():
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"
    batch.append(torch.tensor(tokenizer.encode(txt1)))
    batch.append(torch.tensor(tokenizer.encode(txt2)))
    batch = torch.stack(batch, dim=0)

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    out = model(batch)
    print("Input batch:\n", batch)
    print("\nOutput shape:", out.shape)
    print(out)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params:,}")

    print("Token embedding layer shape:", model.token_embd.weight.shape)
    print("Output layer shape:", model.out_head.weight.shape)

    total_params_gpt2 = (
        total_params - sum(p.numel()
            for p in model.out_head.parameters())
    )
    print(f"Number of trainable parameters "
        f"considering weight tying: {total_params_gpt2:,}"
    )


    transformer_block = TransformerBlock(GPT_CONFIG_124M)
    total_feedforward_params = sum(
        p.numel() for p in transformer_block.feedforward.parameters()
    )
    print(f"total_feedforward_params: {total_feedforward_params}")

    transformer_block = TransformerBlock(GPT_CONFIG_124M)
    total_multinorm_params = sum(
        p.numel() for p in transformer_block.multihead.parameters()
    )
    print(f"total_multinorm_params: {total_multinorm_params}")

    def total_size(model):
        total_params = sum(p.numel() for p in model.parameters())
        total_size_bytes = total_params * 4
        total_size_mb = total_size_bytes / (1024 * 1024)
        print(f"Total number of parameters: {total_params}")
        print(f"Total size of the model: {total_size_mb:.2f} MB")

    total_size(model)

    # GPT_CONFIG_MEDIUM = {
    #     "vocab_size": 50257, # Vocabulary size
    #     "context_length": 1024, # Context length
    #     "emb_dim": 1024, # Embedding dimension
    #     "n_heads": 16, # Number of attention heads
    #     "n_layers": 24, # Number of layers
    #     "drop_rate": 0.1, # Dropout rate
    #     "qkv_bias": False # Query-Key-Value bias
    # }
    # model_medium = GPTModel(GPT_CONFIG_MEDIUM)
    # total_size(model_medium)

    # GPT_CONFIG_LARGE = {
    #     "vocab_size": 50257, # Vocabulary size
    #     "context_length": 1024, # Context length
    #     "emb_dim": 1280, # Embedding dimension
    #     "n_heads": 20, # Number of attention heads
    #     "n_layers": 36, # Number of layers
    #     "drop_rate": 0.1, # Dropout rate
    #     "qkv_bias": False # Query-Key-Value bias
    # }
    # model_large = GPTModel(GPT_CONFIG_LARGE)
    # total_size(model_large)

    # GPT_CONFIG_XL = {
    #     "vocab_size": 50257, # Vocabulary size
    #     "context_length": 1024, # Context length
    #     "emb_dim": 1600, # Embedding dimension
    #     "n_heads": 25, # Number of attention heads
    #     "n_layers": 48, # Number of layers
    #     "drop_rate": 0.1, # Dropout rate
    #     "qkv_bias": False # Query-Key-Value bias
    # }
    # model_xl = GPTModel(GPT_CONFIG_XL)
    # total_size(model_xl)

def generate_text_simple(model, idx, max_new_tokens, context_size):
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

def text_generate_loop():
    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    model = GPTModel(GPT_CONFIG_124M)
    start_context = "Hello, I am"
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    model.eval()
    out = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=GPT_CONFIG_124M["context_length"]
    )
    print("Output:", out)
    print("Output length:", len(out[0]))

    decoded_text = tokenizer.decode(out.squeeze(0).tolist())
    print(decoded_text)

if __name__ == '__main__':
    text_generate_loop()