"""
BPE Tokenizer Training for English and Urdu
Uses Byte Pair Encoding (BPE) subword tokenization
"""

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing


def train_tokenizer(sentences, vocab_size=30000, save_path='tokenizer.json'):
    """
    Train a BPE tokenizer on given sentences
    
    Args:
        sentences: List of sentences to train on
        vocab_size: Vocabulary size
        save_path: Path to save the tokenizer
    
    Returns:
        Trained tokenizer
    """
    # Initialize BPE tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    
    # Use whitespace pre-tokenization
    tokenizer.pre_tokenizer = Whitespace()
    
    # Configure trainer
    trainer = BpeTrainer(
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True
    )
    
    # Train
    tokenizer.train_from_iterator(sentences, trainer=trainer)
    
    # Add post-processing to add [CLS] and [SEP] tokens
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", tokenizer.token_to_id("[CLS]")),
            ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ],
    )
    
    # Save tokenizer
    tokenizer.save(save_path)
    
    return tokenizer


def main():
    print("="*80)
    print("Training BPE Tokenizers")
    print("="*80)
    
    # Load training data
    print("\nLoading training data...")
    
    with open('data/train.en', 'r', encoding='utf-8') as f:
        train_en = [line.strip() for line in f if line.strip()]
    
    with open('data/train.ur', 'r', encoding='utf-8') as f:
        train_ur = [line.strip() for line in f if line.strip()]
    
    print(f"English sentences: {len(train_en)}")
    print(f"Urdu sentences: {len(train_ur)}")
    
    # Train English tokenizer
    print("\n" + "-"*40)
    print("Training English tokenizer...")
    en_tokenizer = train_tokenizer(
        train_en,
        vocab_size=30000,
        save_path='en_tokenizer.json'
    )
    print(f"✓ English vocab size: {en_tokenizer.get_vocab_size()}")
    
    # Train Urdu tokenizer
    print("\n" + "-"*40)
    print("Training Urdu tokenizer...")
    ur_tokenizer = train_tokenizer(
        train_ur,
        vocab_size=30000,
        save_path='ur_tokenizer.json'
    )
    print(f"✓ Urdu vocab size: {ur_tokenizer.get_vocab_size()}")
    
    # Test tokenizers
    print("\n" + "="*80)
    print("Testing tokenizers:")
    print("="*80)
    
    test_en = "hello, how are you today?"
    test_ur = "آپ کیسے ہیں؟"
    
    en_encoded = en_tokenizer.encode(test_en)
    ur_encoded = ur_tokenizer.encode(test_ur)
    
    print(f"\nEnglish: '{test_en}'")
    print(f"  Tokens: {en_encoded.tokens}")
    print(f"  IDs: {en_encoded.ids}")
    
    print(f"\nUrdu: '{test_ur}'")
    print(f"  Tokens: {ur_encoded.tokens}")
    print(f"  IDs: {ur_encoded.ids}")
    
    print("\n✓ Tokenizers saved to 'en_tokenizer.json' and 'ur_tokenizer.json'")


if __name__ == '__main__':
    main()
