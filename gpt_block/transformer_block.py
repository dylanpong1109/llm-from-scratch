import torch
import torch.nn as nn
import tiktoken
from multi_attention import MultiHeadAttention

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_layers": 12, # Number of layers
    "drop_rate": 0.1, # Dropout rate
    "qkv_bias": False # Query-Key-Value bias
}

class DummyGPTModel(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.token_embd = torch.nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.position_embd = torch.nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.dropout_block = nn.Dropout(cfg['drop_rate'])
        self.layer_norm = DummyLayerNorm(cfg["emb_dim"])
        self.transformer_block = nn.Sequential(
                *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    
    def forward(self, input):
        n_batch, n_length = input.shape
        token_embd = self.token_embd(input)
        position_embd = self.position_embd(torch.arange(n_length))
        x = token_embd + position_embd
        x = self.dropout_block(x)
        x = self.transformer_block(x)
        x = self.layer_norm(x)
        output = self.out_head(x)
        return output

class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
    
    def forward(self, x):
        return x

class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5) -> None:
        super().__init__()
    
    def forward(self, x):
        return x



tokenizer = tiktoken.get_encoding("gpt2")
batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)

torch.manual_seed(123)
model = DummyGPTModel(GPT_CONFIG_124M)
logits = model(batch)
print("Output shape:", logits.shape)
print(logits)

class LayerNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5) -> None:
        super().__init__()
        self.eps = eps        
        ## self.scale and self.shift shared across all tokens and samples for each embedding dimension
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    
    def forward(self, x):
        x_mean = x.mean(dim=-1, keepdim=True)
        x_var = x.var(dim=-1, unbiased=False, keepdim=True)
        x = (x - x_mean) / torch.sqrt(x_var + self.eps)
        ## Layer Norm has learning parameters
        return self.scale * x + self.shift

torch.manual_seed(123)
batch_example = torch.randn(2, 5)
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)
print(out)
ln = LayerNorm(emb_dim=6)
out_ln = ln(out)
print(out_ln)

mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
print("Mean:\n", mean)
print("Variance:\n", var)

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

ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768)
out = ffn(x)
print(out.shape)

class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut) -> None:
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.Sequential(
            nn.Sequential(
                nn.Linear(layer_sizes[0], layer_sizes[1]),
               GELU()),

            nn.Sequential(
                nn.Linear(layer_sizes[1], layer_sizes[2]),
                GELU()),

            nn.Sequential(
                nn.Linear(layer_sizes[2], layer_sizes[3]),
                GELU()),

            nn.Sequential(
                nn.Linear(layer_sizes[3], layer_sizes[4]),
                GELU()),

            nn.Sequential(
                nn.Linear(layer_sizes[4], layer_sizes[5]),
                GELU()),
        )

    def forward(self, x):
        for layer in self.layers:
            x_out = layer(x)
            if self.use_shortcut and x.shape == x_out.shape:
                x = x_out + x
            else:
                x = x_out
        return x            

layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([[1., 0., -1.]])
torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False)

def print_gradients(model, x):
    output = model(x)
    target = torch.tensor([[0.]])
    loss = nn.MSELoss()
    loss = loss(output, target)
    loss.backward()
    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

print_gradients(model_without_shortcut, sample_input)

torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True
)
print_gradients(model_with_shortcut, sample_input)

class TransformerBlock(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.layernorm1 = LayerNorm(cfg['emb_dim'])
        self.multinorm = MultiHeadAttention(cfg['emb_dim'], cfg['emb_dim'], cfg['context_length'], 
                            cfg['drop_rate'], cfg['n_heads'], cfg['qkv_bias'])
        self.layernorm2 = LayerNorm(cfg['emb_dim'])
        self.dropout = nn.Dropout(cfg['drop_rate'])
        self.feedforward = FeedForward(cfg)

    def forward(self, x):
        x_in = x
        x_in = self.layernorm1(x_in)
        x_in = self.multinorm(x_in)
        x_in = self.dropout(x_in)
        x = x_in + x
        x = self.layernorm2(x)
        x = self.feedforward(x)
        x = self.dropout(x)
        x = x_in + x
        return x

torch.manual_seed(123)
x = torch.rand(2, 4, 768)
block = TransformerBlock(GPT_CONFIG_124M)
output = block(x)
print("Input shape:", x.shape)
print("Output shape:", output.shape)

