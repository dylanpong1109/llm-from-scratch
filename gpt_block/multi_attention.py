import torch
import torch.nn as nn
from single_attention import CasualAttention

class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, n, in_dim, out_dim, context_length, 
                dropout, qkv_bias=False) -> None:
        super().__init__()
        self.heads = nn.ModuleList([CasualAttention(in_dim, out_dim, 
            context_length, dropout, qkv_bias) for i in range(n)])
    
    def forward(self, batch):
        return torch.cat([attn(batch) for attn in self.heads], dim=-1)

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66], 
    [0.57, 0.85, 0.64], 
    [0.22, 0.58, 0.33], 
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
) # shape (6, 3)

batch = torch.stack((inputs, inputs), dim=0)
torch.manual_seed(123)
context_length = batch.shape[1]
multi_head = MultiHeadAttentionWrapper(2, 3, 1, 6, 0)
print(multi_head(batch))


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
        
        ## contiguous is needed as context_vec is transposed in previous logic
        ## Pytorch store vector in 1d block of number with strides telling how many positions to jump
        ## view() does not rearrange data; it only reinterprets the same memory with a new shape 
        ## so the tensor's size and stride must be compatible with the requested shape 
        ## transpose may changed the stride, causing view to fail
        ## contiguous copies the tensor but rearrange contiguously, hence view will work
        context_vec = context_vec.contiguous().view(n_batch, n_tokens, self.num_heads * self.heads_dim)
        context_vec = self.out_proj(context_vec)
        return context_vec

torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
# tensor([[[0.3190, 0.4858],
# [0.2943, 0.3897],
# [0.2856, 0.3593],
# [0.2693, 0.3873],
# [0.2639, 0.3928],
# [0.2575, 0.4028]],
# [[0.3190, 0.4858],
# [0.2943, 0.3897],
# [0.2856, 0.3593],
# [0.2693, 0.3873],
# [0.2639, 0.3928],
# [0.2575, 0.4028]]], grad_fn=<ViewBackward0>)
# context_vecs.shape: torch.Size([2, 6, 2])

mha_gpt2 = MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12)
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(count_parameters(mha_gpt2))




