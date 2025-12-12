"""
Evaluate fine-tuned mBART model
"""

import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
from sacrebleu import corpus_bleu
from tqdm import tqdm
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./mbart_final')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--num_examples', type=int, default=10)
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    print("Loading fine-tuned mBART model...")
    tokenizer = MBart50TokenizerFast.from_pretrained(args.model_path, src_lang="en_XX", tgt_lang="ur_PK")
    model = MBartForConditionalGeneration.from_pretrained(args.model_path)
    model.to(device)
    model.eval()
    
    print("✓ Model loaded")
    
    # Load test data
    print("\nLoading test data...")
    with open(f'{args.data_dir}/test.en', 'r', encoding='utf-8') as f:
        test_src = [line.strip() for line in f]
    
    with open(f'{args.data_dir}/test.ur', 'r', encoding='utf-8') as f:
        test_tgt = [line.strip() for line in f]
    
    print(f"Test sentences: {len(test_src)}")
    
    # Translate
    print("\nTranslating...")
    predictions = []
    
    for src_sent in tqdm(test_src):
        inputs = tokenizer(src_sent, return_tensors="pt", max_length=128, truncation=True).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.lang_code_to_id["ur_PK"],
                max_length=128,
                num_beams=5,
                early_stopping=True
            )
        
        pred = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        predictions.append(pred)
    
    # Calculate BLEU score
    bleu = corpus_bleu(predictions, [test_tgt])
    
    print("\n" + "="*80)
    print(f"mBART BLEU Score: {bleu.score:.2f}")
    print("="*80)
    
    # Show examples
    print("\nExample Translations:")
    print("-"*80)
    
    for i in range(min(args.num_examples, len(test_src))):
        print(f"\nExample {i+1}:")
        print(f"  Source:     {test_src[i]}")
        print(f"  Predicted:  {predictions[i]}")
        print(f"  Reference:  {test_tgt[i]}")
    
    # Save predictions
    with open('mbart_predictions.txt', 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(pred + '\n')
    
    print("\n✓ Predictions saved to 'mbart_predictions.txt'")


if __name__ == '__main__':
    main()
