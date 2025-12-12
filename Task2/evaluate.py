"""
Evaluation Script with BLEU Score
"""

import torch
from tokenizers import Tokenizer
from sacrebleu import corpus_bleu
from tqdm import tqdm
import argparse

from model import TransformerModel


def translate(sentence, model, src_tokenizer, tgt_tokenizer, device, max_len=128):
    """
    Translate a single sentence using greedy decoding
    """
    model.eval()
    
    # Get special token IDs
    bos_id = tgt_tokenizer.token_to_id("[CLS]")
    eos_id = tgt_tokenizer.token_to_id("[SEP]")
    
    # Encode source sentence and truncate to max_len
    src_encoded = src_tokenizer.encode(sentence.lower())
    src_ids = src_encoded.ids[:max_len]  # Truncate to max_len
    src_ids = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    # Start with BOS token
    tgt_ids = torch.tensor([[bos_id]], dtype=torch.long).to(device)
    
    with torch.no_grad():
        # Encode source
        memory = model.encode(src_ids)
        
        for _ in range(max_len):
            # Decode
            output = model.decode(tgt_ids, memory)
            
            # Get next token (greedy)
            next_token = output[0, -1, :].argmax().item()
            
            # Stop if EOS token
            if next_token == eos_id:
                break
            
            # Append next token
            tgt_ids = torch.cat([
                tgt_ids,
                torch.tensor([[next_token]], dtype=torch.long).to(device)
            ], dim=1)
    
    # Decode output
    translated_ids = tgt_ids[0].tolist()
    translated_text = tgt_tokenizer.decode(translated_ids, skip_special_tokens=True)
    
    return translated_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--num_examples', type=int, default=10)
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load tokenizers
    print("Loading tokenizers...")
    en_tokenizer = Tokenizer.from_file('en_tokenizer.json')
    ur_tokenizer = Tokenizer.from_file('ur_tokenizer.json')
    
    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = ur_tokenizer.get_vocab_size()
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    
    # Get model config from checkpoint or use defaults
    model_config = checkpoint.get('model_config', {
        'd_model': 256,
        'nhead': 8,
        'num_encoder_layers': 4,
        'num_decoder_layers': 4,
        'dim_feedforward': 1024,
        'dropout': 0.1,
        'max_len': args.max_len
    })
    
    model = TransformerModel(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=model_config.get('d_model', 256),
        nhead=model_config.get('nhead', 8),
        num_encoder_layers=model_config.get('num_encoder_layers', 4),
        num_decoder_layers=model_config.get('num_decoder_layers', 4),
        dim_feedforward=model_config.get('dim_feedforward', 1024),
        dropout=model_config.get('dropout', 0.1),
        max_len=args.max_len
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']} (val_loss: {checkpoint['val_loss']:.4f})")
    
    # Load test data
    print("\nLoading test data...")
    with open(f'{args.data_dir}/test.en', 'r', encoding='utf-8') as f:
        test_src = [line.strip() for line in f]
    
    with open(f'{args.data_dir}/test.ur', 'r', encoding='utf-8') as f:
        test_tgt = [line.strip() for line in f]
    
    print(f"Test sentences: {len(test_src)}")
    
    # Translate test set
    print("\nTranslating test set...")
    predictions = []
    
    for src_sent in tqdm(test_src):
        pred = translate(src_sent, model, en_tokenizer, ur_tokenizer, device, args.max_len)
        predictions.append(pred)
    
    # Calculate BLEU score
    bleu = corpus_bleu(predictions, [test_tgt])
    
    print("\n" + "="*80)
    print(f"BLEU Score: {bleu.score:.2f}")
    print("="*80)
    
    # Show example translations
    print("\nExample Translations:")
    print("-"*80)
    
    for i in range(min(args.num_examples, len(test_src))):
        print(f"\nExample {i+1}:")
        print(f"  Source:     {test_src[i]}")
        print(f"  Predicted:  {predictions[i]}")
        print(f"  Reference:  {test_tgt[i]}")
    
    # Save predictions
    with open('predictions.txt', 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(pred + '\n')
    
    print("\n✓ Predictions saved to 'predictions.txt'")


if __name__ == '__main__':
    main()
