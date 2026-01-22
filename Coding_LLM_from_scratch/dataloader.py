import torch
from torch.utils.data import Dataset, DataLoader

class PretrainDataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        token_ids_lst = tokenizer.encode(txt)

        self.input_ids = []
        self.target_ids = []

        for i in range(0, len(token_ids_lst)-max_length-1, stride):
            self.input_ids.append(torch.tensor(token_ids_lst[i:i+max_length]))
            self.target_ids.append(torch.tensor(token_ids_lst[i+1:i+max_length+1]))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader(txt, tokenizer, max_length, batch_size, shuffle, drop_last, stride, num_workers):

    dataset = PretrainDataset(
        txt=txt,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride,
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
        )
    return dataloader