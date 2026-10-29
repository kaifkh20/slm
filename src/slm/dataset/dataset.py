import torch
from torch.utils.data import Dataset

class SLMDataset(Dataset):
    def __init__(self,dataset,context_length):
        self.dataset = torch.tensor(dataset)
        self.context_length = context_length

    def __len__(self):
        return len(self.dataset) - self.context_length

    def __getitem__(self,idx):
        x = self.dataset[idx:idx+self.context_length]
        y = self.dataset[idx+1:idx+1+self.context_length]

        return x,y