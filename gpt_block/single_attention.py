import torch
import torch.nn as nn

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66], 
    [0.57, 0.85, 0.64], 
    [0.22, 0.58, 0.33], 
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
) # shape (6, 3)

in_dim = inputs.shape[1]
out_dim = 2
torch.manual_seed(123)
w_q = torch.nn.Parameter(torch.rand(in_dim, out_dim), requires_grad=False)
w_k = torch.nn.Parameter(torch.rand(in_dim, out_dim), requires_grad=False)
w_v = torch.nn.Parameter(torch.rand(in_dim, out_dim), requires_grad=False)

x_2 = inputs[1]
query_2 = x_2 @ w_q
keys = inputs @ w_k
values = inputs @ w_v
print(keys)
print(values)

attn_score_2 = query_2 @ keys.T
print(attn_score_2)
print(attn_score_2.shape)
attn_weights_2 = torch.softmax(attn_score_2 / out_dim ** 0.5, -1)
print(attn_weights_2)

context_vec_2 = attn_weights_2 @ values
print(context_vec_2)

class SelfAttention_v1(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(in_dim, out_dim))
        self.W_keys = nn.Parameter(torch.rand(in_dim, out_dim))
        self.W_values = nn.Parameter(torch.rand(in_dim, out_dim))
    
    def forward(self, inputs):
        query = inputs @ self.W_query
        keys = inputs @ self.W_keys
        values = inputs @ self.W_values
        attn_score = query @ keys.T
        attn_weights = torch.softmax(attn_score / self.W_query.shape[-1] ** 0.5, -1)
        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(3, 2)
context = sa_v1(inputs)
print(context)

class SelfAttention_v2(nn.Module):
    def __init__(self, in_dim, out_dim, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(in_dim, out_dim, qkv_bias)
        self.W_keys = nn.Linear(in_dim, out_dim, qkv_bias)
        self.W_values = nn.Linear(in_dim, out_dim, qkv_bias)
    
    def forward(self, inputs):
        query = self.W_query(inputs)
        keys = self.W_keys(inputs)
        values = self.W_values(inputs)
        attn_score = query @ keys.T
        attn_weights = torch.softmax(attn_score / keys.shape[-1] ** 0.5, -1)
        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(3, 2)
print(sa_v2(inputs))

# # Exercise 3.1, replace sa_v2 weight with sa_v1
# sa_v1.W_query = torch.nn.Parameter(sa_v2.W_query.weight.T)
# sa_v1.W_keys = torch.nn.Parameter(sa_v2.W_keys.weight.T)
# sa_v1.W_values = torch.nn.Parameter(sa_v2.W_values.weight.T)
# print(sa_v1(inputs))

query = sa_v2.W_query(inputs)
keys = sa_v2.W_keys(inputs)
attn_score = query @ keys.T
attn_weights = torch.softmax(attn_score / keys.shape[-1] ** 0.5, -1)

masked_simple = torch.tril(torch.ones(inputs.shape[0], inputs.shape[0]))
masked_simple = attn_weights * masked_simple
masked_simple = masked_simple / torch.sum(masked_simple, 1, keepdim=True)
print(masked_simple)


mask = torch.triu(torch.ones(inputs.shape[0], inputs.shape[0]), diagonal=1)
masked = attn_score.masked_fill(mask.bool(), -torch.inf)
masked = torch.softmax(masked / keys.shape[-1] ** 0.5, -1)
print(masked)
print(masked @ sa_v2.W_values(inputs))


class CasualAttention(nn.Module):
    def __init__(self, in_dim, out_dim, context_length, 
                dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(in_dim, out_dim, qkv_bias)
        self.W_keys = nn.Linear(in_dim, out_dim, qkv_bias)
        self.W_values = nn.Linear(in_dim, out_dim, qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, 
                    context_length), diagonal=1))
    
    def forward(self, batch):
        query = self.W_query(batch)
        keys = self.W_keys(batch)
        values = self.W_values(batch)
        attn_score = query @ keys.transpose(1, 2)
        masked = attn_score.masked_fill(self.mask.bool(), -torch.inf)
        attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, -1)
        context_vec = attn_weights @ values
        return context_vec

batch = torch.stack((inputs, inputs), dim=0)
torch.manual_seed(789)
ca = CasualAttention(3, 2, 6, 0.5)
result = ca(batch)
print(result)
print(result.shape)