import torch
from torch.utils.data import Dataset

class FineTuneDataset(Dataset):
    def __init__(self, data, tokenizer, text_column, label_column, max_length=None, pad_token_id=50256):

        self.data = data
        self.max_length = max_length
        self.label_column = label_column

        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data[text_column]
        ]

        if self.max_length is None:
            self._get_max_length()
        
        if self.max_length < 1:
            raise ValueError("self.max_length < 1!")

        self.encoded_texts = [
            encoded_text[:self.max_length] for encoded_text in self.encoded_texts
        ]        

        self.encoded_texts = [
            encoded_text + ([pad_token_id] * (self.max_length - len(encoded_text))) for encoded_text in self.encoded_texts
        ]

    def _get_max_length(self):
        self.max_length = max([len(x) for x in self.encoded_texts])

    def __getitem__(self, idx):
        encoded_text = self.encoded_texts[idx]
        label = self.data[self.label_column][idx]
        return (
            torch.tensor(encoded_text, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


    def __len__(self):
        return len(self.data)