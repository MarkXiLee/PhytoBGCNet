import os

# Optional: export HF_ENDPOINT to use a mirror in restricted networks.
# Left unset here so the default Hugging Face endpoint is used.

# Fix potentially invalid OMP_NUM_THREADS environment variable (common in some container environments)
if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def parse_args():
    parser = argparse.ArgumentParser(description="Train ESM-2 model for Plant BGC Sub-gene prediction")
    parser.add_argument("--model_name", type=str, default="facebook/esm2_t12_35M_UR50D", help="Pretrained model path or name")
    parser.add_argument("--data_dir", type=str, default="dataset/processed", help="Directory containing train.csv, val.csv")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size per GPU")
    parser.add_argument("--eval_batch_size", type=int, default=4, help="Evaluation batch size per GPU")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Number of steps to accumulate gradients")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max_length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use_class_weights", action="store_true", help="Use class weights for imbalanced dataset")
    parser.add_argument("--local_files_only", action="store_true", help="Only use local cached files (no internet connection)")
    return parser.parse_args()

class CustomTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.args.device)
        else:
            self.class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            loss_fct = nn.CrossEntropyLoss()
        
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        # In newer transformers versions, loss should be divided by num_items_in_batch if provided
        if num_items_in_batch is not None:
            # We don't divide here because CrossEntropyLoss with reduction="mean" (the default) 
            # already averages over the batch. If reduction="sum" was used, we would divide.
            # Just accepting the argument is enough to fix the TypeError.
            pass

        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], average=None, zero_division=0
    )

    binary_labels = (labels != 0).astype(int)
    binary_predictions = (predictions != 0).astype(int)
    bgc_precision, bgc_recall, bgc_f1, _ = precision_recall_fscore_support(
        binary_labels, binary_predictions, average="binary", zero_division=0
    )

    return {
        "accuracy": acc,
        "f1": macro_f1,
        "precision": macro_precision,
        "recall": macro_recall,
        "non_bgc_precision": per_class_precision[0],
        "non_bgc_recall": per_class_recall[0],
        "non_bgc_f1": per_class_f1[0],
        "biosynthetic_precision": per_class_precision[1],
        "biosynthetic_recall": per_class_recall[1],
        "biosynthetic_f1": per_class_f1[1],
        "other_precision": per_class_precision[2],
        "other_recall": per_class_recall[2],
        "other_f1": per_class_f1[2],
        "bgc_binary_precision": bgc_precision,
        "bgc_binary_recall": bgc_recall,
        "bgc_binary_f1": bgc_f1,
    }

def main():
    args = parse_args()
    set_seed(args.seed)

    # Load dataset
    data_files = {
        "train": os.path.join(args.data_dir, "train.csv"),
        "validation": os.path.join(args.data_dir, "val.csv"),
    }
    dataset = load_dataset("csv", data_files=data_files)

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)

    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["sequence"],
            truncation=True,
            max_length=args.max_length
        )

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["id", "sequence"])
    tokenized_datasets.set_format("torch")
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Compute class weights if needed
    class_weights = None
    if args.use_class_weights:
        train_df = pd.read_csv(data_files["train"])
        class_counts = train_df['label'].value_counts().sort_index().values
        total_samples = np.sum(class_counts)
        num_classes = len(class_counts)
        # formula: total_samples / (num_classes * count)
        class_weights = total_samples / (num_classes * class_counts)
        print(f"Computed class weights: {class_weights}")

    # Initialize model
    # Labels: 0 -> non-bgc, 1 -> biosynthetic, 2 -> other
    num_labels = 3
    id2label = {0: "non-bgc", 1: "biosynthetic", 2: "other"}
    label2id = {"non-bgc": 0, "biosynthetic": 1, "other": 2}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        local_files_only=args.local_files_only
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1, # Only keep the best model and the current model to save disk space
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir="./logs",
        logging_steps=50,
        fp16=torch.cuda.is_available(), # use mixed precision if GPU available
        gradient_checkpointing=True, # enables gradient checkpointing to save memory
        report_to="none" # disable wandb or other reporting tools by default
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=class_weights
    )

    print("Starting training...")
    trainer.train()

    # Save final model
    trainer.save_model(os.path.join(args.output_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "best_model"))
    print("Training complete and model saved.")

if __name__ == "__main__":
    main()
