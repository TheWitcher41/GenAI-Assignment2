"""
Dataset and DataLoader for English-Urdu Translation
"""

import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


class TranslationDataset(Dataset):
    """
    Dataset for parallel English-Urdu sentence pairs
    """
    
    def __init__(self, src_file, tgt_file, src_tokenizer_path, tgt_tokenizer_path, max_len=128):
        """
        Args:
            src_file: Path to source (English) sentences
            tgt_file: Path to target (Urdu) sentences
            src_tokenizer_path: Path to source tokenizer JSON
            tgt_tokenizer_path: Path to target tokenizer JSON
            max_len: Maximum sequence length
        """
        self.src_sentences = self._load_sentences(src_file)
        self.tgt_sentences = self._load_sentences(tgt_file)
        
        assert len(self.src_sentences) == len(self.tgt_sentences), \
            f"Mismatch: {len(self.src_sentences)} src vs {len(self.tgt_sentences)} tgt"
        
        # Load tokenizers
        self.src_tokenizer = Tokenizer.from_file(src_tokenizer_path)
        self.tgt_tokenizer = Tokenizer.from_file(tgt_tokenizer_path)
        
        self.max_len = max_len
        
        # Special token IDs
        self.src_pad_id = self.src_tokenizer.token_to_id("[PAD]")
        self.tgt_pad_id = self.tgt_tokenizer.token_to_id("[PAD]")
        self.tgt_bos_id = self.tgt_tokenizer.token_to_id("[CLS]")  # Beginning of sentence
        self.tgt_eos_id = self.tgt_tokenizer.token_to_id("[SEP]")  # End of sentence
    
    def _load_sentences(self, file_path):
        """Load sentences from file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx):
        src_text = self.src_sentences[idx]
        tgt_text = self.tgt_sentences[idx]
        
        # Tokenize
        src_encoded = self.src_tokenizer.encode(src_text)
        tgt_encoded = self.tgt_tokenizer.encode(tgt_text)
        
        # Get token IDs (tokenizer adds [CLS] and [SEP])
        src_ids = src_encoded.ids[:self.max_len]
        
        # For decoder: input starts with BOS, output ends with EOS
        # Remove the [CLS] and [SEP] added by tokenizer, add them manually
        tgt_content = tgt_encoded.ids[1:-1]  # Remove [CLS] and [SEP]
        tgt_input = [self.tgt_bos_id] + tgt_content[:self.max_len - 1]
        tgt_output = tgt_content[:self.max_len - 1] + [self.tgt_eos_id]
        
        return {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output, dtype=torch.long)
        }


def collate_fn(batch):
    """Custom collate function with padding"""
    src_batch = [item['src'] for item in batch]
    tgt_input_batch = [item['tgt_input'] for item in batch]
    tgt_output_batch = [item['tgt_output'] for item in batch]
    
    # Pad sequences (using 3 as [PAD] token ID)
    pad_id = 3
    src_padded = torch.nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=pad_id)
    tgt_input_padded = torch.nn.utils.rnn.pad_sequence(tgt_input_batch, batch_first=True, padding_value=pad_id)
    tgt_output_padded = torch.nn.utils.rnn.pad_sequence(tgt_output_batch, batch_first=True, padding_value=pad_id)
    
    # Create padding masks (True for padding positions)
    src_padding_mask = (src_padded == pad_id)
    tgt_padding_mask = (tgt_input_padded == pad_id)
    
    return {
        'src': src_padded,
        'tgt_input': tgt_input_padded,
        'tgt_output': tgt_output_padded,
        'src_padding_mask': src_padding_mask,
        'tgt_padding_mask': tgt_padding_mask
    }


def get_dataloader(
    src_file,
    tgt_file,
    src_tokenizer_path,
    tgt_tokenizer_path,
    batch_size=32,
    max_len=128,
    shuffle=True,
    num_workers=0
):
    """Create DataLoader for translation dataset"""
    dataset = TranslationDataset(
        src_file, tgt_file,
        src_tokenizer_path, tgt_tokenizer_path,
        max_len
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader
