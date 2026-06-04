import json
import random
import tiktoken
from functools import partial
from torch.utils.data import Dataset, DataLoader
import torch

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.input_chunk = []
        for d in data:
            input_text = format_input(d)
            output_text = f"\n\n### Response:\n{d['output']}"
            formatted_text = tokenizer.encode(input_text + output_text, allowed_special={"<|endoftext|>"})
            
            self.input_chunk.append(formatted_text)

    def __len__(self):
        return len(self.input_chunk)

    def __getitem__(self, index):
        return self.input_chunk[index]

def format_input(entry):
    starter = "Below is an instruction that describes a task. Write a response that appropriately completes the request."
    instruction = entry['instruction']
    input = entry['input']
    # output = entry['output']
    if input:
        input_text = "\n\n" + "### Input:\n" + input
    else:
        input_text = ""
    
    return starter + "\n\n" + "### Instruction:\n" + instruction + input_text


def random_split(data, train_frac, test_frac):
    # random.shuffle(data)
    train_idx = int(len(data) * train_frac)
    test_idx = train_idx + int(len(data) * test_frac)
    train_data = data[:train_idx]
    test_data = data[train_idx:test_idx]
    valid_data = data[test_idx:]
    return train_data, valid_data, test_data

def custom_collate_draft_1(batch, pad_token_id=50256, device="cpu"):
    batch_max_length = 0
    padded_data = []
    for i in batch:
        if batch_max_length < len(i):
            batch_max_length = len(i)
    for i in batch:
        pad_list = [pad_token_id] * (batch_max_length - len(i))
        padded_data.append(i + pad_list)
    return torch.tensor(padded_data).to(device)

def custom_collate_fn(batch, pad_token_id=50256, device="cpu", ignore_index=-100, allowed_max_length=None,):
    batch_max_length = 0
    padded_input = []
    padded_output = []
    for i in batch:
        if batch_max_length < len(i) + 1:
            batch_max_length = len(i) + 1
    for i in batch:
        pad_list = [pad_token_id] * (batch_max_length - len(i))
        input_token = i + pad_list[:-1]
        output_pad_list = [ignore_index for _ in range(len(pad_list)-1)]
        output_token = i[1:] + [pad_list[0]] + output_pad_list
        if allowed_max_length is not None:
            input_token = input_token[:allowed_max_length]
            output_token = output_token[:allowed_max_length]
        padded_input.append(input_token)
        padded_output.append(output_token)
    return torch.tensor(padded_input).to(device), torch.tensor(padded_output).to(device)

def data_loader():
    with open('./fine_tune_instruction_dataset/instruction-data.json', 'r') as f:
        raw_json = json.load(f)
    format_data = format_input(raw_json[50])
    print(format_data)

    train_frac, test_frac = 0.85, 0.1
    train_data, valid_data, test_data = random_split(raw_json, train_frac, test_frac)
    print(len(train_data), len(valid_data), len(test_data))

    tokenizer = tiktoken.get_encoding("gpt2")
    print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))

    # inputs_1 = [0, 1, 2, 3, 4]
    # inputs_2 = [5, 6]
    # inputs_3 = [7, 8, 9]
    # batch = (
    #     inputs_1,
    #     inputs_2,
    #     inputs_3
    # )
    # print(custom_collate_draft_1(batch))

    # inputs, targets = custom_collate_fn(batch)
    # print(inputs)
    # print(targets)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)
    num_workers = 0
    batch_size = 8
    torch.manual_seed(123)
    
    train_dataset = InstructionDataset(train_data, tokenizer)
    valid_dataset = InstructionDataset(valid_data, tokenizer)
    test_dataset = InstructionDataset(test_data, tokenizer)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        collate_fn=customized_collate_fn
    )
    val_loader = DataLoader(
        dataset=valid_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=customized_collate_fn
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=customized_collate_fn
    )

    print("Train loader:")
    for inputs, targets in train_loader:
        print(inputs.shape, targets.shape)

    return train_loader, val_loader, test_data, valid_data[0]
    

if __name__=="__main__":
    data_loader()