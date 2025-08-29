import torch
from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self, data_path, tokenizer, block_size=128):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = f.read()
        self.tok = tokenizer
        self.ids = tokenizer.encode(self.data)
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.ids) - self.block_size)

    def __getitem__(self, idx):
        x = torch.tensor(self.ids[idx:idx+self.block_size], dtype=torch.long)
        y = torch.tensor(self.ids[idx+1:idx+1+self.block_size], dtype=torch.long)
        return x, y
