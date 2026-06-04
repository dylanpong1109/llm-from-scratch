import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV(Dataset):
    def __init__(self, raw_text, tokenizer, max_length, stride) -> None:
        self.enc_text = tokenizer.encode(raw_text)
        self.input_chunk = []
        self.target_chunk = []
        for i in range(0, len(self.enc_text) - max_length , stride):
            self.input_chunk.append(torch.tensor(self.enc_text[i:i+max_length]))
            self.target_chunk.append(torch.tensor(self.enc_text[i+1:i+max_length+1]))
    
    def __len__(self):
        return len(self.input_chunk)

    def __getitem__(self, index):
        return [self.input_chunk[index], self.target_chunk[index]]
        
def embedding_layer(inputs, max_length):
    vocab_size = 50257
    output_dim = 256
    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    token_embeddings = token_embedding_layer(inputs)
    print("Token embedding shape:\n", token_embeddings.shape)

    position_embedding_layer = torch.nn.Embedding(max_length, output_dim)
    print("Position embeddings shape:\n", position_embedding_layer.weight)
    position_embeddings = position_embedding_layer(torch.arange(max_length))
    print("Position embeddings shape:\n", position_embeddings.shape)

    return token_embeddings + position_embeddings

def create_dataloader_v1(raw_text, batch_size, max_length, stride, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    print(tokenizer)
    ds = GPTDatasetV(raw_text, tokenizer, max_length, stride)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, 
                    drop_last=drop_last, num_workers=num_workers)
    # no yield, this makes create_dataloader_v1 a generator function, 
    # which by default implement Iterator (i.e. no iter() is need)
    return dl

def main():
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    print(raw_text[:30])
    max_length = 4
    dataloader = create_dataloader_v1(
        raw_text, batch_size=8, max_length=max_length, stride=4, shuffle=False)
    data_iter = iter(dataloader) # make dataloader a iterator (using __getitem__ start from index-0)
    inputs, targets = next(data_iter)
    print("Inputs:\n", inputs)
    print("\nTargets:\n", targets)
    token_embeddings = embedding_layer(inputs, max_length=max_length)
    print("Token embeddings shape:\n", token_embeddings.shape)

if __name__ == "__main__":
    main()