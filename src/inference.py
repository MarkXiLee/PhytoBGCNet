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
import torch
import pandas as pd
from Bio import SeqIO
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Predict Plant BGC Sub-genes using trained ESM-2 model")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the trained model directory")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer (defaults to model_dir)")
    parser.add_argument("--input_fasta", type=str, required=True, help="Input FASTA file with protein sequences")
    parser.add_argument("--output_csv", type=str, default="predictions.csv", help="Output CSV file for predictions")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for inference")
    parser.add_argument("--max_length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument("--prob_threshold", type=float, default=0.5, help="Minimum probability to consider a gene as a BGC sub-gene")
    parser.add_argument("--save_fasta", action="store_true", help="If set, save the predicted positive sequences into a new fasta file")
    parser.add_argument("--output_fasta", type=str, default="predicted_bgc_genes.fasta", help="Output FASTA file for predicted positive sequences")
    parser.add_argument("--local_files_only", action="store_true", help="Only use local cached files (no internet connection)")
    return parser.parse_args()

def main():
    args = parse_args()

    # Load tokenizer and model
    print(f"Loading model from {args.model_dir}...")
    tokenizer_path = args.tokenizer if args.tokenizer else args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Reading input sequences from {args.input_fasta}...")
    sequences = []
    ids = []
    full_records = []
    for record in SeqIO.parse(args.input_fasta, "fasta"):
        ids.append(record.id)
        full_records.append(record)
        # truncate if necessary
        seq = str(record.seq)
        if len(seq) > args.max_length - 2:
            seq = seq[:args.max_length - 2]
        sequences.append(seq)
    
    print(f"Total sequences to predict: {len(sequences)}")

    results = []
    id2label = model.config.id2label

    # Inference in batches
    with torch.no_grad():
        # Using tqdm to show progress, elapsed time, and estimated remaining time
        for i in tqdm(range(0, len(sequences), args.batch_size), desc="Analyzing genome"):
            batch_seqs = sequences[i:i+args.batch_size]
            batch_ids = ids[i:i+args.batch_size]
            
            inputs = tokenizer(batch_seqs, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1).cpu().numpy()
            probs = probs.cpu().numpy()
            
            for j, pred_idx in enumerate(preds):
                pred_label = id2label[pred_idx]
                results.append({
                    "id": batch_ids[j],
                    "prediction": pred_label,
                    "prob_non_bgc": probs[j][0],
                    "prob_biosynthetic": probs[j][1],
                    "prob_other": probs[j][2]
                })

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {args.output_csv}")

    # Save positive predictions to FASTA if requested
    if args.save_fasta:
        predicted_positives = []
        for i, row in df.iterrows():
            # Check if prediction is not 'non-bgc' and probability is above threshold
            if row['prediction'] != 'non-bgc':
                prob = row[f'prob_{row["prediction"]}']
                if prob >= args.prob_threshold:
                    predicted_positives.append(full_records[i])
        
        if len(predicted_positives) > 0:
            SeqIO.write(predicted_positives, args.output_fasta, "fasta")
            print(f"Saved {len(predicted_positives)} predicted BGC sub-genes to {args.output_fasta}")
        else:
            print(f"No sequences met the criteria for BGC sub-genes. {args.output_fasta} was not created.")

if __name__ == "__main__":
    main()
