"""
Fine-tune mBART for English-to-Urdu Translation
Uses facebook/mbart-large-50 multilingual model
"""

from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from transformers import DataCollatorForSeq2Seq
from datasets import Dataset
import torch
from sacrebleu import corpus_bleu
import argparse


def load_data(en_file, ur_file):
    """Load parallel data"""
    with open(en_file, 'r', encoding='utf-8') as f:
        en_texts = [line.strip() for line in f]
    with open(ur_file, 'r', encoding='utf-8') as f:
        ur_texts = [line.strip() for line in f]
    return {"en": en_texts, "ur": ur_texts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--output_dir', type=str, default='./mbart_results')
    parser.add_argument('--final_dir', type=str, default='./mbart_final')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Fine-tuning mBART for English-to-Urdu Translation")
    print("="*80)
    
    # Load mBART model and tokenizer
    print("\nLoading mBART model...")
    model_name = "facebook/mbart-large-50"
    tokenizer = MBart50TokenizerFast.from_pretrained(model_name, src_lang="en_XX", tgt_lang="ur_PK")
    model = MBartForConditionalGeneration.from_pretrained(model_name)
    
    print("✓ Model and tokenizer loaded")
    
    # Load data
    print("\nLoading data...")
    train_data = load_data(f'{args.data_dir}/train.en', f'{args.data_dir}/train.ur')
    val_data = load_data(f'{args.data_dir}/val.en', f'{args.data_dir}/val.ur')
    
    train_dataset = Dataset.from_dict(train_data)
    val_dataset = Dataset.from_dict(val_data)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Preprocessing function
    def preprocess_function(examples):
        inputs = examples["en"]
        targets = examples["ur"]
        
        model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding=False)
        
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=128, truncation=True, padding=False)
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    # Tokenize datasets
    print("\nTokenizing datasets...")
    tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=["en", "ur"])
    tokenized_val = val_dataset.map(preprocess_function, batched=True, remove_columns=["en", "ur"])
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Compute metrics
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        
        if isinstance(preds, tuple):
            preds = preds[0]
        
        # Replace -100 with pad token
        labels_copy = labels.copy()
        labels_copy[labels_copy == -100] = tokenizer.pad_token_id
        
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels_copy, skip_special_tokens=True)
        
        result = corpus_bleu(decoded_preds, [decoded_labels])
        
        return {"bleu": result.score}
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        warmup_steps=500,
    )
    
    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("\n" + "="*80)
    print("Starting fine-tuning...")
    print("="*80)
    
    trainer.train()
    
    # Save final model
    model.save_pretrained(args.final_dir)
    tokenizer.save_pretrained(args.final_dir)
    
    print("\n" + "="*80)
    print(f"✓ Fine-tuning completed!")
    print(f"✓ Model saved to '{args.final_dir}'")
    print("="*80)


if __name__ == '__main__':
    main()
