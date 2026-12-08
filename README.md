# PhytoBGCNet

**PhytoBGCNet** is a three-stage deep learning pipeline for discovering biosynthetic gene clusters (BGCs) in plant genomes from a genome assembly and its protein set.

## Release status

| Component | Status | Where |
|---|---|---|
| Source code | available | this repository |
| Model weights (Stages 1–3) | **to be uploaded** | Zenodo archive (link will be added here) |
| Data-preparation scripts and split manifests | available | [PhytoBGCNet-DataScript](https://github.com/MarkXiLee/PhytoBGCNet-DataScript) |
| Manuscript | in preparation | — |

This repository currently contains the source code only.

## Pipeline

| Stage | Input | Method | Output |
|---|---|---|---|
| **1** | proteome FASTA | fine-tuned ESM-2 (`facebook/esm2_t30_150M_UR50D`) three-class protein classifier | non-bgc / biosynthetic / other, with probabilities |
| **2** | Stage 1 output + GFF3 | graph attention network over gene neighbourhoods, followed by connected components and rule-based post-processing | BGC clusters with gene membership |
| **3** | BGC protein set | ESM-2 embeddings + 2-layer Transformer | one of six product classes |

Stage 3 is decoupled from Stages 1–2 and can be run on its own from a set of protein sequences alone.

## Requirements

- Python ≥ 3.8 (3.8.10 was used for all reported results)
- PyTorch ≥ 2.4 with a matching CUDA build (CUDA 12.1 tested)
- About 6 GB of GPU memory for a full plant proteome; CPU-only inference is possible but slow

```bash
conda create -n phytobgcnet python=3.8 -y
conda activate phytobgcnet
pip install -r requirements.txt
```

## Model weights

Weights are **not stored in this repository** and are **not yet publicly available**; the Zenodo archive will be uploaded and linked here. Once downloaded, place the files as follows:

```
model_archive/checkpoints_150M/best_model/      # Stage 1 (Hugging Face format directory)
gnn_edge_v2/best_gat_edge_model.pth             # Stage 2
dataset_stage2_gnn_v2/graph_edge/scaler.pkl     # Stage 2 feature scaler
checkpoints/product/best_product_model.pt       # Stage 3
```

## Quick start

Full pipeline on a plant genome (proteome FASTA + GFF3):

```bash
python src/run_pipeline.py \
  --proteome_faa  geneData/GCF_000001735.4_TAIR10.1_protein.faa \
  --gff3          geneData/GCF_000001735.4_TAIR10.1_genomic.gff \
  --stage1_model_dir       model_archive/checkpoints_150M/best_model/ \
  --stage2_model_path      gnn_edge_v2/best_gat_edge_model.pth \
  --stage2_scaler_path     dataset_stage2_gnn_v2/graph_edge/scaler.pkl \
  --stage3_checkpoint_path checkpoints/product/best_product_model.pt \
  --output_dir runs/my_genome \
  --dist_threshold 50000 --edge_threshold 0.6 \
  --gap_split_bp 25000 --bridge_split_threshold 0.8 \
  --rescue_min_prob 0.85 --rescue_max_dist_bp 50000 --min_cluster_genes 2
```

Standalone product prediction for a single BGC protein set:

```bash
python src/product_inference.py \
  --bgc_faa my_bgc.faa \
  --checkpoint_path checkpoints/product/best_product_model.pt \
  --output_csv my_bgc_products.csv
```

## Inputs and outputs

- Inputs: a protein FASTA and a GFF3 annotation for the same assembly. Stage 3 alone accepts a `--bgc_faa` file, or a `metadata.csv` + `proteins.csv` pair.
- Output: `final_bgc_predictions.csv` — cluster coordinates, member gene IDs, predicted product type and confidence.

## Evaluation

```bash
# Stage 1 on a held-out split
python src/evaluate.py --checkpoint model_archive/checkpoints_150M/best_model \
  --data_dir <data_dir> --split test --max_length 1024

# Stage 3 on a prepared cluster set
python src/product_inference.py --metadata_path metadata.csv --proteins_path proteins.csv \
  --checkpoint_path checkpoints/product/best_product_model.pt \
  --split test --output_csv product_predictions.csv --batch_size 1
```

`--batch_size` must be 1 for Stage 3 inference.

## Data availability

- Training labels are derived from local plantiSMASH v2.0.4 runs. The data-construction scripts and the per-protein split manifests are available in the companion data-preparation repository [PhytoBGCNet-DataScript](https://github.com/MarkXiLee/PhytoBGCNet-DataScript).
- The benchmark is drawn from MIBiG v4.0.1 (https://mibig.secondarymetabolites.org/).
- Supplementary tables and figures accompany the manuscript; they will be uploaded with the manuscript and the Zenodo archive.

## Citation

Manuscript in preparation (2026). Citation details will be added upon publication.

## License

MIT — see [LICENSE](LICENSE).
