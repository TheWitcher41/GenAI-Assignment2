"""
Interactive Translation Demo
"""

import torch
from tokenizers import Tokenizer
from model import TransformerModel


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("English-to-Urdu Translation Demo")
    print("="*80)
    print(f"Device: {device}")
    
    # Load tokenizers
    print("\nLoading tokenizers...")
    en_tokenizer = Tokenizer.from_file('en_tokenizer.json')
    ur_tokenizer = Tokenizer.from_file('ur_tokenizer.json')
    
    # Load model
    print("Loading model...")
    model = TransformerModel(
        src_vocab_size=en_tokenizer.get_vocab_size(),
        tgt_vocab_size=ur_tokenizer.get_vocab_size(),
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        max_len=128
    ).to(device)
    
    try:
        checkpoint = torch.load('checkpoints/best_model.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"✓ Model loaded (epoch {checkpoint['epoch']}, val_loss: {checkpoint['val_loss']:.4f})")
    except FileNotFoundError:
        print("✗ No trained model found. Please train the model first.")
        return
    
    # Special token IDs
    bos_id = ur_tokenizer.token_to_id("[CLS]")
    eos_id = ur_tokenizer.token_to_id("[SEP]")
    
    def translate(sentence, max_len=128):
        """Translate a sentence"""
        src_encoded = en_tokenizer.encode(sentence.lower())
        src_ids = torch.tensor(src_encoded.ids, dtype=torch.long).unsqueeze(0).to(device)
        
        tgt_ids = torch.tensor([[bos_id]], dtype=torch.long).to(device)
        
        with torch.no_grad():
            memory = model.encode(src_ids)
            
            for _ in range(max_len):
                output = model.decode(tgt_ids, memory)
                next_token = output[0, -1, :].argmax().item()
                
                if next_token == eos_id:
                    break
                
                tgt_ids = torch.cat([
                    tgt_ids,
                    torch.tensor([[next_token]], dtype=torch.long).to(device)
                ], dim=1)
        
        return ur_tokenizer.decode(tgt_ids[0].tolist(), skip_special_tokens=True)
    
    # Interactive loop
    print("\n" + "="*80)
    print("Type your English sentence and press Enter to translate.")
    print("Type 'quit' or 'exit' to stop.")
    print("="*80)
    
    examples = [
        "hello, how are you?",
        "what is your name?",
        "i love you",
        "thank you very much",
        "good morning"
    ]
    
    print("\nExample sentences:")
    for i, ex in enumerate(examples, 1):
        print(f"  {i}. {ex}")
    print()
    
    while True:
        try:
            english_text = input("English: ").strip()
            
            if english_text.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not english_text:
                continue
            
            urdu_translation = translate(english_text)
            print(f"Urdu:    {urdu_translation}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == '__main__':
    main()
