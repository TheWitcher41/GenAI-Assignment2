"""
Data Preprocessing Script
Combines datasets and creates train/val/test splits
"""

import os
import random
from pathlib import Path
from sklearn.model_selection import train_test_split


def load_sentences(file_path):
    """Load sentences from file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def save_sentences(sentences, file_path):
    """Save sentences to file"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for sent in sentences:
            f.write(sent + '\n')


def normalize_urdu(text):
    """Basic Urdu text normalization"""
    # Remove extra spaces
    text = ' '.join(text.split())
    return text


def main():
    print("="*80)
    print("Data Preprocessing for English-Urdu Translation")
    print("="*80)
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Collect all parallel sentences
    english_sentences = []
    urdu_sentences = []
    
    # 1. Load from Kaggle corpus (if exists)
    corpus_en = 'Data/Datakaggle/english-corpus.txt'
    corpus_ur = 'Data/Datakaggle/urdu-corpus.txt'
    
    if os.path.exists(corpus_en) and os.path.exists(corpus_ur):
        en_sents = load_sentences(corpus_en)
        ur_sents = load_sentences(corpus_ur)
        min_len = min(len(en_sents), len(ur_sents))
        english_sentences.extend(en_sents[:min_len])
        urdu_sentences.extend(ur_sents[:min_len])
        print(f"✓ Loaded {min_len} pairs from Kaggle corpus")
    
    # 2. Load from Bible corpus
    bible_dir = 'Data/umc005-corpus/bible'
    if os.path.exists(bible_dir):
        for split in ['train', 'dev', 'test']:
            en_file = f'{bible_dir}/{split}.en'
            ur_file = f'{bible_dir}/{split}.ur'
            if os.path.exists(en_file) and os.path.exists(ur_file):
                en_sents = load_sentences(en_file)
                ur_sents = load_sentences(ur_file)
                min_len = min(len(en_sents), len(ur_sents))
                english_sentences.extend(en_sents[:min_len])
                urdu_sentences.extend(ur_sents[:min_len])
                print(f"✓ Loaded {min_len} pairs from Bible {split}")
    
    # 3. Load from Quran corpus
    quran_dir = 'Data/umc005-corpus/quran'
    if os.path.exists(quran_dir):
        for split in ['train', 'dev', 'test']:
            en_file = f'{quran_dir}/{split}.en'
            ur_file = f'{quran_dir}/{split}.ur'
            if os.path.exists(en_file) and os.path.exists(ur_file):
                en_sents = load_sentences(en_file)
                ur_sents = load_sentences(ur_file)
                min_len = min(len(en_sents), len(ur_sents))
                english_sentences.extend(en_sents[:min_len])
                urdu_sentences.extend(ur_sents[:min_len])
                print(f"✓ Loaded {min_len} pairs from Quran {split}")
    
    print(f"\nTotal sentence pairs collected: {len(english_sentences)}")
    
    # Preprocess
    print("\nPreprocessing...")
    english_sentences = [sent.lower().strip() for sent in english_sentences]
    urdu_sentences = [normalize_urdu(sent) for sent in urdu_sentences]
    
    # Filter out empty pairs
    valid_pairs = [(en, ur) for en, ur in zip(english_sentences, urdu_sentences) 
                   if en and ur and len(en) > 1 and len(ur) > 1]
    english_sentences = [pair[0] for pair in valid_pairs]
    urdu_sentences = [pair[1] for pair in valid_pairs]
    
    print(f"Valid pairs after filtering: {len(english_sentences)}")
    
    # Shuffle data
    combined = list(zip(english_sentences, urdu_sentences))
    random.seed(42)
    random.shuffle(combined)
    english_sentences, urdu_sentences = zip(*combined)
    english_sentences = list(english_sentences)
    urdu_sentences = list(urdu_sentences)
    
    # Create train/val/test splits (80/10/10)
    train_en, temp_en, train_ur, temp_ur = train_test_split(
        english_sentences, urdu_sentences, test_size=0.2, random_state=42
    )
    val_en, test_en, val_ur, test_ur = train_test_split(
        temp_en, temp_ur, test_size=0.5, random_state=42
    )
    
    # Save splits
    save_sentences(train_en, 'data/train.en')
    save_sentences(train_ur, 'data/train.ur')
    save_sentences(val_en, 'data/val.en')
    save_sentences(val_ur, 'data/val.ur')
    save_sentences(test_en, 'data/test.en')
    save_sentences(test_ur, 'data/test.ur')
    
    print("\n" + "="*80)
    print("Data splits created:")
    print(f"  Train: {len(train_en)} pairs")
    print(f"  Val:   {len(val_en)} pairs")
    print(f"  Test:  {len(test_en)} pairs")
    print("="*80)
    
    # Show examples
    print("\nExample pairs:")
    for i in range(min(3, len(train_en))):
        print(f"\n{i+1}. EN: {train_en[i][:80]}...")
        print(f"   UR: {train_ur[i][:80]}...")


if __name__ == '__main__':
    main()
