import os

# Optional: export HF_ENDPOINT to use a mirror in restricted networks.
# Left unset here so the default Hugging Face endpoint is used.

# Fix potentially invalid OMP_NUM_THREADS environment variable
if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained ESM-2 checkpoint on val/test data")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint directory")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path (defaults to checkpoint path)")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing val.csv, test.csv, external_test.csv")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test", "external_test", "all"], help="Which split to evaluate")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="Evaluation batch size per GPU")
    parser.add_argument("--max_length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument("--output_file", type=str, default=None, help="Optional: save predictions to CSV")
    return parser.parse_args()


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

    # Determine splits to evaluate
    if args.split == "all":
        splits = ["val", "test", "external_test"]
    else:
        splits = [args.split]

    # Load tokenizer and model
    tokenizer_path = args.tokenizer if args.tokenizer else args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    print(f"Loaded model from: {args.checkpoint}")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    label_names = ["non-bgc", "biosynthetic", "other"]

    for split in splits:
        csv_file = os.path.join(args.data_dir, f"{split}.csv")
        if not os.path.exists(csv_file):
            print(f"Skipping {split}: {csv_file} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Evaluating on: {split}")
        print(f"{'='*60}")

        dataset = load_dataset("csv", data_files={"eval": csv_file})

        def tokenize_function(examples):
            return tokenizer(
                examples["sequence"],
                truncation=True,
                max_length=args.max_length
            )

        tokenized = dataset.map(tokenize_function, batched=True, remove_columns=["id", "sequence"])
        tokenized.set_format("torch")

        training_args = TrainingArguments(
            output_dir="/tmp/eval_tmp",
            per_device_eval_batch_size=args.eval_batch_size,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        predictions = trainer.predict(tokenized["eval"])
        metrics = predictions.metrics

        print(f"\nMetrics for {split}:")
        for k, v in sorted(metrics.items()):
            if k.startswith("test_"):
                print(f"  {k[5:]}: {v:.4f}")

        # Classification report
        preds = np.argmax(predictions.predictions, axis=-1)
        labels = predictions.label_ids
        print(f"\nClassification Report ({split}):")
        print(classification_report(labels, preds, target_names=label_names, digits=4))

        # Save predictions if requested
        if args.output_file:
            df = pd.read_csv(csv_file)
            probs = torch.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()
            out_suffix = f"_{split}" if args.split == "all" else ""
            out_path = args.output_file.replace(".csv", f"{out_suffix}.csv")
            df["prediction"] = [label_names[p] for p in preds]
            df["prob_non_bgc"] = probs[:, 0]
            df["prob_biosynthetic"] = probs[:, 1]
            df["prob_other"] = probs[:, 2]
            df.to_csv(out_path, index=False)
            print(f"Predictions saved to: {out_path}")


if __name__ == "__main__":
    main()
