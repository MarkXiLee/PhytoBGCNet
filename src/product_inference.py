"""PhytoBGCNet — standalone product-type inference for a BGC protein set."""

import os
import warnings

# Optional: export HF_ENDPOINT to use a mirror in restricted networks.
# Left unset here so the default Hugging Face endpoint is used.

if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

warnings.filterwarnings(
    "ignore",
    message=r"You are using `torch\.load` with `weights_only=False`.*",
    category=FutureWarning,
)

import argparse
import pandas as pd
import torch
from Bio import SeqIO
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from product_dataset import ProductDataset, ProductCollator
from product_model import ProductClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="PhytoBGCNet: standalone product-type inference with ESM-2 + Transformer")
    parser.add_argument("--metadata_path", type=str, default=None)
    parser.add_argument("--proteins_path", type=str, default=None)
    parser.add_argument("--clusters_csv", type=str, default=None, help="Input predicted_complete_bgcs.csv from stage-2 inference")
    parser.add_argument("--proteome_faa", type=str, default=None, help="Proteome FAA used to map ProteinID to sequence")
    parser.add_argument("--bgc_faa", type=str, default=None, help="A single BGC FAA file; all proteins in it are treated as one BGC sample")
    parser.add_argument("--sample_id", type=str, default=None, help="Sample name used when --bgc_faa is provided")
    parser.add_argument("--prepared_input_dir", type=str, default="product_inference_input", help="Directory used when preparing inference input from stage-2 output")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--split", type=str, default="all")
    parser.add_argument("--output_csv", type=str, default="product_predictions.csv")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_protein_length", type=int, default=512)
    parser.add_argument("--max_proteins", type=int, default=8)
    parser.add_argument("--protein_select_strategy", type=str, default="priority_head_tail", choices=["head", "head_tail", "priority_head_tail"])
    parser.add_argument("--default_label", type=str, default="unknown")
    parser.add_argument("--local_files_only", action="store_true")
    return parser.parse_args()


def load_fasta_dict(faa_path):
    seqs = {}
    for record in SeqIO.parse(faa_path, "fasta"):
        seqs[record.id] = str(record.seq)
    return seqs


def prepare_inference_inputs(clusters_csv, proteome_faa, output_dir, default_label):
    os.makedirs(output_dir, exist_ok=True)

    clusters = pd.read_csv(clusters_csv)
    required_cols = {"ProteinID", "Contig_ID", "Start", "End", "Predicted_Cluster_ID"}
    missing_cols = required_cols - set(clusters.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in clusters_csv: {sorted(missing_cols)}")

    seq_dict = load_fasta_dict(proteome_faa)
    if not seq_dict:
        raise ValueError("No sequences loaded from proteome_faa")

    proteins_rows = []
    metadata_rows = []
    grouped = clusters.groupby("Predicted_Cluster_ID", sort=True)
    sample_index = 1

    for cluster_id, group in grouped:
        group = group.sort_values(["Start", "End", "ProteinID"]).reset_index(drop=True)
        sample_id = f"PRED_{sample_index:04d}"
        contig_id = group["Contig_ID"].iloc[0]
        bgc_start = int(group["Start"].min())
        bgc_end = int(group["End"].max())

        total_aa_length = 0
        max_protein_len = 0
        kept_count = 0

        for gene_order, (_, row) in enumerate(group.iterrows(), start=1):
            protein_id = str(row["ProteinID"])
            seq = seq_dict.get(protein_id)
            if not seq:
                continue

            seq_len = len(seq)
            total_aa_length += seq_len
            max_protein_len = max(max_protein_len, seq_len)
            kept_count += 1

            proteins_rows.append({
                "sample_id": sample_id,
                "protein_id": protein_id,
                "gene_id": "NA",
                "gene_order": gene_order,
                "strand": row["Strand"] if "Strand" in row and pd.notna(row["Strand"]) else "NA",
                "gene_type": row["Stage1_Label"] if "Stage1_Label" in row and pd.notna(row["Stage1_Label"]) else "unknown",
                "pfam": "NA",
                "sequence": seq,
                "length_full": seq_len,
                "length_used": seq_len,
                "is_truncated": 0,
            })

        if kept_count == 0:
            sample_index += 1
            continue

        metadata_rows.append({
            "sample_id": sample_id,
            "cluster_id": cluster_id,
            "species": "NA",
            "genome_accession": "NA",
            "contig_id": contig_id,
            "bgc_start": bgc_start,
            "bgc_end": bgc_end,
            "product_label_level1": default_label,
            "product_label_level2": "NA",
            "label_mode": "single_label",
            "evidence_level": "predicted",
            "source_db": "gnn_inference",
            "source_ref": os.path.basename(clusters_csv),
            "protein_count": kept_count,
            "core_protein_count": "NA",
            "max_protein_len": max_protein_len,
            "total_aa_length": total_aa_length,
            "stage2_source_file": os.path.basename(clusters_csv),
            "stage2_model_version": "NA",
            "split": "all",
            "notes": "generated_from_predicted_complete_bgcs",
        })
        sample_index += 1

    metadata_df = pd.DataFrame(metadata_rows)
    proteins_df = pd.DataFrame(proteins_rows)
    metadata_path = os.path.join(output_dir, "metadata.csv")
    proteins_path = os.path.join(output_dir, "proteins.csv")
    metadata_df.to_csv(metadata_path, index=False)
    proteins_df.to_csv(proteins_path, index=False)
    return metadata_path, proteins_path, len(metadata_df), len(proteins_df)


def prepare_inference_inputs_from_bgc_faa(bgc_faa, output_dir, default_label, sample_id=None):
    os.makedirs(output_dir, exist_ok=True)

    records = list(SeqIO.parse(bgc_faa, "fasta"))
    if not records:
        raise ValueError(f"No sequences loaded from bgc_faa: {bgc_faa}")

    sample_id = sample_id or os.path.splitext(os.path.basename(bgc_faa))[0]

    proteins_rows = []
    total_aa_length = 0
    max_protein_len = 0

    for gene_order, record in enumerate(records, start=1):
        seq = str(record.seq)
        if not seq:
            continue
        seq_len = len(seq)
        total_aa_length += seq_len
        max_protein_len = max(max_protein_len, seq_len)

        proteins_rows.append({
            "sample_id": sample_id,
            "protein_id": record.id,
            "gene_id": "NA",
            "gene_order": gene_order,
            "strand": "NA",
            "gene_type": "unknown",
            "pfam": "NA",
            "sequence": seq,
            "length_full": seq_len,
            "length_used": seq_len,
            "is_truncated": 0,
        })

    if not proteins_rows:
        raise ValueError(f"No valid (non-empty) protein sequences found in bgc_faa: {bgc_faa}")

    metadata_rows = [{
        "sample_id": sample_id,
        "cluster_id": sample_id,
        "species": "NA",
        "genome_accession": "NA",
        "contig_id": "NA",
        "bgc_start": "NA",
        "bgc_end": "NA",
        "product_label_level1": default_label,
        "product_label_level2": "NA",
        "label_mode": "single_label",
        "evidence_level": "external",
        "source_db": "external_faa",
        "source_ref": os.path.basename(bgc_faa),
        "protein_count": len(proteins_rows),
        "core_protein_count": "NA",
        "max_protein_len": max_protein_len,
        "total_aa_length": total_aa_length,
        "stage2_source_file": "NA",
        "stage2_model_version": "NA",
        "split": "all",
        "notes": "generated_from_external_bgc_faa",
    }]

    metadata_df = pd.DataFrame(metadata_rows)
    proteins_df = pd.DataFrame(proteins_rows)
    metadata_path = os.path.join(output_dir, "metadata.csv")
    proteins_path = os.path.join(output_dir, "proteins.csv")
    metadata_df.to_csv(metadata_path, index=False)
    proteins_df.to_csv(proteins_path, index=False)
    return metadata_path, proteins_path, len(metadata_df), len(proteins_df)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata_path = args.metadata_path
    proteins_path = args.proteins_path

    if args.bgc_faa:
        metadata_path, proteins_path, cluster_count, protein_count = prepare_inference_inputs_from_bgc_faa(
            bgc_faa=args.bgc_faa,
            output_dir=args.prepared_input_dir,
            default_label=args.default_label,
            sample_id=args.sample_id,
        )
        print(
            f"Prepared inference input from external BGC faa | metadata={metadata_path} | proteins={proteins_path} | "
            f"samples={cluster_count} | proteins={protein_count}"
        )
    elif args.clusters_csv or args.proteome_faa:
        if not args.clusters_csv or not args.proteome_faa:
            raise ValueError("When using stage-2 direct inference, both --clusters_csv and --proteome_faa are required.")
        metadata_path, proteins_path, cluster_count, protein_count = prepare_inference_inputs(
            clusters_csv=args.clusters_csv,
            proteome_faa=args.proteome_faa,
            output_dir=args.prepared_input_dir,
            default_label=args.default_label,
        )
        print(
            f"Prepared inference input | metadata={metadata_path} | proteins={proteins_path} | "
            f"clusters={cluster_count} | proteins={protein_count}"
        )

    if not metadata_path or not proteins_path:
        raise ValueError("Provide one of: (--metadata_path and --proteins_path), (--clusters_csv and --proteome_faa), or --bgc_faa.")

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    label2id = checkpoint["label2id"]
    raw_id2label = checkpoint["id2label"]
    id2label = {int(k): v for k, v in raw_id2label.items()} if isinstance(next(iter(raw_id2label.keys())), str) else raw_id2label
    model_name = args.model_name or checkpoint["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=args.local_files_only)
    dataset = ProductDataset(
        metadata_path=metadata_path,
        proteins_path=proteins_path,
        split=args.split,
        label2id=label2id,
        max_protein_length=args.max_protein_length,
        max_proteins=args.max_proteins,
        require_label=False,
        protein_select_strategy=args.protein_select_strategy,
    )
    if len(dataset) == 0:
        raise ValueError("No valid inference samples found. Check sample_id matching between metadata.csv and proteins.csv.")

    collator = ProductCollator(
        tokenizer=tokenizer,
        max_protein_length=args.max_protein_length,
        max_proteins=args.max_proteins,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = ProductClassifier(
        esm_model_name=model_name,
        num_labels=len(label2id),
        hidden_dim=checkpoint["config"].get("hidden_dim", 256),
        num_attention_heads=checkpoint["config"].get("num_attention_heads", 4),
        num_transformer_layers=checkpoint["config"].get("num_transformer_layers", 2),
        dropout=checkpoint["config"].get("dropout", 0.1),
        local_files_only=args.local_files_only,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        f"Start inference | samples={len(dataset)} | split={args.split} | max_proteins={args.max_proteins} | "
        f"max_protein_length={args.max_protein_length} | protein_select_strategy={args.protein_select_strategy}"
    )

    results = []
    for batch in loader:
        labels = batch.pop("labels")
        sample_ids = batch.pop("sample_ids")
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            protein_mask=batch["protein_mask"].to(device),
        )
        probs = torch.softmax(outputs["logits"], dim=-1)
        preds = probs.argmax(dim=-1)

        for i, sample_id in enumerate(sample_ids):
            pred_id = int(preds[i].item())
            true_label = id2label[int(labels[i].item())] if int(labels[i].item()) >= 0 else "NA"
            row = {
                "sample_id": sample_id,
                "prediction": id2label[pred_id],
                "confidence": float(probs[i, pred_id].item()),
                "true_label": true_label,
            }
            for class_id, class_name in id2label.items():
                row[f"prob_{class_name}"] = float(probs[i, int(class_id)].item())
            results.append(row)

    pd.DataFrame(results).to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {args.output_csv}")


if __name__ == "__main__":
    main()
