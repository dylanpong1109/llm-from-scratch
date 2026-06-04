import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66], 
    [0.57, 0.85, 0.64], 
    [0.22, 0.58, 0.33], 
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
) # shape (6, 3)

attn_scores_2 = torch.empty(inputs.shape[0])

for i in range(inputs.shape[0]):
    attn_scores_2[i] = torch.dot(inputs[i], inputs[1])

print(attn_scores_2)

## Simple average
# attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
# print(attn_weights_2_tmp)

## softmax
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print(attn_weights_2)
print(attn_weights_2.sum())

context_vec_2 = torch.zeros(inputs.shape[1])
for idx, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[idx] * x_i
print(context_vec_2)

attn_scores = inputs @ inputs.T
print(attn_scores)
attn_weights = torch.softmax(attn_scores, dim=1)
print(attn_weights)
context_vec = attn_weights @ inputs
print(context_vec)
