import os
import warnings
import time
from datetime import timedelta

# Optional: export HF_ENDPOINT to use a mirror in restricted networks.
# Left unset here so the default Hugging Face endpoint is used.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cpu\.amp\.autocast\(args\.\.\.\)` is deprecated.*",
    category=FutureWarning,
)

import argparse
import json
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from product_dataset import ProductDataset, ProductCollator, build_label_mappings
from product_model import ProductClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train product type classifier with Transformer + ESM-2")
    parser.add_argument("--metadata_path", type=str, default="dataset_stage3_product_type_v1/metadata.csv")
    parser.add_argument("--proteins_path", type=str, default="dataset_stage3_product_type_v1/proteins.csv")
    parser.add_argument("--model_name", type=str, default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--output_dir", type=str, default="checkpoints/product")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_protein_length", type=int, default=1024)
    parser.add_argument("--max_proteins", type=int, default=64)
    parser.add_argument("--protein_select_strategy", type=str, default="priority_head_tail", choices=["head", "head_tail", "priority_head_tail"])
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_attention_heads", type=int, default=4)
    parser.add_argument("--num_transformer_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--log_interval", type=int, default=10)
    return parser.parse_args()


def compute_metrics(labels, preds):
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return str(timedelta(seconds=seconds))


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False):
    model.eval()
    losses = []
    all_labels = []
    all_preds = []

    amp_dtype = torch.float16 if use_amp and device.type == "cuda" else None

    for batch in loader:
        labels = batch.pop("labels").to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                protein_mask=batch["protein_mask"].to(device),
                labels=labels,
            )
        losses.append(outputs["loss"].item())
        preds = outputs["logits"].argmax(dim=-1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    label2id, id2label = build_label_mappings(args.metadata_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)

    train_dataset = ProductDataset(
        metadata_path=args.metadata_path,
        proteins_path=args.proteins_path,
        split="train",
        label2id=label2id,
        max_protein_length=args.max_protein_length,
        max_proteins=args.max_proteins,
        protein_select_strategy=args.protein_select_strategy,
    )
    val_dataset = ProductDataset(
        metadata_path=args.metadata_path,
        proteins_path=args.proteins_path,
        split="val",
        label2id=label2id,
        max_protein_length=args.max_protein_length,
        max_proteins=args.max_proteins,
        protein_select_strategy=args.protein_select_strategy,
    )

    if len(train_dataset) == 0:
        raise ValueError("No train samples found. Please split metadata.csv before training.")
    if len(val_dataset) == 0:
        raise ValueError("No val samples found. Please split metadata.csv before training.")

    collator = ProductCollator(
        tokenizer=tokenizer,
        max_protein_length=args.max_protein_length,
        max_proteins=args.max_proteins,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)

    model = ProductClassifier(
        esm_model_name=args.model_name,
        num_labels=len(label2id),
        hidden_dim=args.hidden_dim,
        num_attention_heads=args.num_attention_heads,
        num_transformer_layers=args.num_transformer_layers,
        dropout=args.dropout,
        local_files_only=args.local_files_only,
    ).to(device)

    if args.gradient_checkpointing:
        model.esm.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, int(np.ceil(len(train_loader) / args.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(total_steps * args.warmup_ratio),
        total_steps,
    )

    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_path = os.path.join(args.output_dir, "best_product_model.pt")

    global_start_time = time.time()
    total_micro_steps = len(train_loader)
    total_optimizer_steps = steps_per_epoch

    print(
        f"Start training | train_samples={len(train_dataset)} | val_samples={len(val_dataset)} | "
        f"epochs={args.epochs} | micro_steps/epoch={total_micro_steps} | opt_steps/epoch={total_optimizer_steps} | "
        f"fp16={use_amp} | gradient_checkpointing={args.gradient_checkpointing} | "
        f"grad_accum_steps={args.gradient_accumulation_steps} | max_proteins={args.max_proteins} | "
        f"max_protein_length={args.max_protein_length} | protein_select_strategy={args.protein_select_strategy}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)
        epoch_start_time = time.time()

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            amp_dtype = torch.float16 if use_amp else None

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    protein_mask=batch["protein_mask"].to(device),
                    labels=labels,
                )
                loss = outputs["loss"] / args.gradient_accumulation_steps

            scaler.scale(loss).backward()
            epoch_losses.append(loss.item() * args.gradient_accumulation_steps)

            should_step = (step % args.gradient_accumulation_steps == 0) or (step == len(train_loader))
            if should_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step == 1 or step % args.log_interval == 0 or step == total_micro_steps:
                elapsed_epoch = time.time() - epoch_start_time
                elapsed_total = time.time() - global_start_time
                avg_step_time = elapsed_epoch / step
                remaining_epoch = avg_step_time * (total_micro_steps - step)
                avg_epoch_time = elapsed_total / epoch if epoch > 0 else 0.0
                remaining_total = avg_epoch_time * (args.epochs - epoch) + remaining_epoch
                current_loss = epoch_losses[-1] if epoch_losses else 0.0

                print(
                    f"Epoch [{epoch}/{args.epochs}] | Step [{step}/{total_micro_steps}] | "
                    f"Progress {step / total_micro_steps:.1%} | Loss {current_loss:.4f} | "
                    f"Epoch Elapsed {format_seconds(elapsed_epoch)} | Epoch Left {format_seconds(remaining_epoch)} | "
                    f"Total Elapsed {format_seconds(elapsed_total)} | Total Left {format_seconds(remaining_total)}"
                )

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        val_metrics = evaluate(model, val_loader, device, use_amp=use_amp)
        epoch_time = time.time() - epoch_start_time
        total_elapsed = time.time() - global_start_time
        avg_epoch_time = total_elapsed / epoch
        total_left = avg_epoch_time * (args.epochs - epoch)

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} Done | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val F1: {val_metrics['f1']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | Epoch Time: {format_seconds(epoch_time)} | "
            f"Total Elapsed: {format_seconds(total_elapsed)} | ETA: {format_seconds(total_left)}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label2id": label2id,
                    "id2label": id2label,
                    "model_name": args.model_name,
                    "config": vars(args),
                },
                best_path,
            )
            print(f"New best model saved | best_f1={best_f1:.4f} | path={best_path}")

    total_time = time.time() - global_start_time
    with open(os.path.join(args.output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)

    print(f"Training complete | total_time={format_seconds(total_time)} | best_model={best_path}")


if __name__ == "__main__":
    main()
