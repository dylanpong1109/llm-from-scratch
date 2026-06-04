import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
import pandas as pd

class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None,
            pad_token_id=50256):
        df = pd.read_csv(csv_file)
        self.pad_token_id = pad_token_id
        df['encode'] = df['text'].apply(tokenizer.encode)
        
        if max_length:
            self.max_length = max_length
        else:
            self.max_length = df['encode'].str.len().max()
        
        df['encode'] = df['encode'].apply(self._pad_token)
        self.input_chunk = list(df['encode'].apply(lambda x: torch.tensor(x)))
        self.target_chunk = list(df['label'].apply(lambda x: torch.tensor(x)))
    
    def __len__(self):
        return len(self.input_chunk)

    def __getitem__(self, index):
        return [self.input_chunk[index], self.target_chunk[index]]

    def _pad_token(self, encode_list):
        if len(encode_list) < self.max_length:
            for _ in range(self.max_length - len(encode_list)):
                encode_list.append(self.pad_token_id)
        else:
            encode_list = encode_list[:self.max_length]
        return encode_list

def create_balanced_dataset(df):
    df_spam = df[df['spam_ham'] == 'spam']
    n_spam = len(df_spam)
    df_ham = df[df['spam_ham'] == 'ham'].sample(n_spam, random_state=123)
    return pd.concat([df_ham, df_spam], axis=0)
    
def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123)
    train_idx = int(len(df) * train_frac)
    validation_idx =  train_idx + int(len(df) * validation_frac)
    df_train = df.iloc[:train_idx]
    df_valid = df.iloc[train_idx:validation_idx]
    df_test = df.iloc[validation_idx:]
    return df_train, df_valid, df_test


def data_loader():
    df = pd.read_csv("./fine_tune_classifier_dataset/sms_spam_collection/SMSSpamCollection.tsv", sep="\t", header=None)
    df.columns = ['spam_ham', 'text']
    df = create_balanced_dataset(df)
    label_map = {'ham': 0, 'spam': 1}
    df['label'] = df['spam_ham'].map(label_map)
    df_train, df_valid, df_test = random_split(df, 0.7, 0.1)
    
    train_csv_path = './fine_tune_classifier_dataset/train.csv'
    valid_csv_path = './fine_tune_classifier_dataset/valid.csv'
    test_csv_path = './fine_tune_classifier_dataset/test.csv'
    df_train.to_csv(train_csv_path, index=False)
    df_valid.to_csv(valid_csv_path, index=False)
    df_test.to_csv(test_csv_path, index=False)
    
    tokenizer = tiktoken.get_encoding("gpt2")
    train_dataset = SpamDataset(train_csv_path, tokenizer, max_length=None)
    valid_dataset = SpamDataset(valid_csv_path, tokenizer, max_length=train_dataset.max_length)
    test_dataset = SpamDataset(test_csv_path, tokenizer, max_length=train_dataset.max_length)

    num_workers = 0
    batch_size = 8
    torch.manual_seed(123)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        dataset=valid_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader, test_loader, train_dataset.max_length

if __name__ == "__main__":

    train_loader, val_loader, test_loader = data_loader()
    print(f"{len(train_loader)} training batches")
    print(f"{len(val_loader)} validation batches")
    print(f"{len(test_loader)} test batches")