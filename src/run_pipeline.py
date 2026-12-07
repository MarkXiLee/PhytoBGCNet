#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhytoBGCNet — a three-stage pipeline for plant biosynthetic gene cluster discovery

PhytoBGCNet —— 三步流水线一键预测

流程:
  Stage 1  ESM-2 子基因分类        : proteome.faa -> 每个蛋白 non-bgc/biosynthetic/other + 概率
  Stage 2  GNN 边分类组装完整 BGC  : Stage1 CSV + GFF3 坐标 -> predicted_complete_bgcs.csv
  Stage 3  产物类型分类            : Stage2 簇 + proteome.faa -> product_predictions.csv
  汇总     final_bgc_predictions.csv (簇级: 基因列表 + 基因组区间 + 产物类型 + 置信度)

用法 (在仓库根目录下运行):
  python src/run_pipeline.py \
      --proteome_faa species_proteome.faa \
      --gff3 species_genomic.gff3 \
      --stage1_model_dir checkpoints/best_model \
      --stage2_model_path checkpoints/gnn/best_gat_edge_model.pth \
      --stage2_scaler_path dataset/gnn/scaler.pkl \
      --stage3_checkpoint_path checkpoints/product/best_product_model.pt \
      --output_dir pipeline_output

四个模型路径均为必填参数, 不提供默认值, 必须显式指定。

注意:
  - FAA 的 FASTA 头 ID (第一个空格前) 必须与 GFF3 的 protein_id 一致，
    否则第二步合并时会丢失蛋白 (脚本会打印 warning)。
  - 第三步会按簇内 ProteinID 回查 proteome_faa 提取序列。
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent   # src/ 目录 (本脚本及其他步骤脚本所在目录)

STAGE1_SCRIPT = SRC / "inference.py"
STAGE2_SCRIPT = SRC / "gnn_inference.py"
STAGE3_SCRIPT = SRC / "product_inference.py"


def parse_args():
    parser = argparse.ArgumentParser(
        description="PhytoBGCNet: three-stage plant BGC pipeline (protein classification -> GAT assembly -> product typing)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ---- 输入 ----
    parser.add_argument("--proteome_faa", required=True, help="proteome FASTA file")
    parser.add_argument("--gff3", required=True, help="genome GFF3 annotation (must contain protein coordinates; ProteinID must match the FASTA IDs)")
    parser.add_argument("--output_dir", type=str, default="pipeline_output", help="output root directory")

    # ---- 模型 (必须显式指定) ----
    parser.add_argument("--stage1_model_dir", type=str, default=None,
                        help="Stage 1 ESM-2 model directory (output of train.py; required unless --skip_stage1 is set)")
    parser.add_argument("--stage2_model_path", type=str, required=True,
                        help="Stage 2 GAT edge classifier (best_gat_edge_model.pth)")
    parser.add_argument("--stage2_scaler_path", type=str, required=True,
                        help="Stage 2 node-feature scaler (scaler.pkl produced by gnn_dataset.py)")
    parser.add_argument("--stage3_checkpoint_path", type=str, required=True,
                        help="Stage 3 product classifier (best_product_model.pt)")

    # ---- Stage 1 参数 ----
    parser.add_argument("--stage1_batch_size", type=int, default=16, help="Stage 1 inference batch size")
    parser.add_argument("--max_length", type=int, default=1024, help="maximum protein length for Stage 1")
    parser.add_argument("--prob_threshold", type=float, default=0.7,
                        help="probability threshold for writing Stage 1 positive predictions to FASTA")

    # ---- Stage 2 参数 ----
    parser.add_argument("--id_attribute", type=str, default="protein_id",
                        help="GFF3 attribute key used to match protein IDs")
    parser.add_argument("--dist_threshold", type=int, default=50000, help="maximum intergenic distance for candidate edges (bp)")
    parser.add_argument("--edge_threshold", type=float, default=0.6, help="edge probability threshold for same-cluster links")
    parser.add_argument("--min_cluster_genes", type=int, default=2, help="minimum number of genes per output cluster")
    parser.add_argument("--no_tail_trim", action="store_true", help="disable Stage 2 trimming of terminal other-labelled genes (enabled by default)")
    parser.add_argument("--gap_split_bp", type=int, default=25000, help="Stage 2 intra-cluster gap split threshold in bp (0 = disabled)")
    parser.add_argument("--bridge_split_threshold", type=float, default=0.8,
                        help="recursively cut bridge edges below this weight inside a connected component (0 = disabled)")
    parser.add_argument("--rescue_min_prob", type=float, default=0.85,
                        help="Stage 2 singleton rescue: biosynthetic probability threshold (0 = disabled)")
    parser.add_argument("--rescue_max_dist_bp", type=int, default=50000,
                        help="Stage 2 singleton rescue: maximum distance to the nearest cluster in bp (0 = disabled)")

    # ---- Stage 3 参数 ----
    parser.add_argument("--stage3_batch_size", type=int, default=1, help="Stage 3 inference batch size")
    parser.add_argument("--max_proteins", type=int, default=8, help="maximum number of proteins per BGC passed to Stage 3")
    parser.add_argument("--max_protein_length", type=int, default=512, help="maximum protein length passed to ESM-2")
    parser.add_argument("--protein_select_strategy", type=str, default="priority_head_tail",
                        choices=["head", "head_tail", "priority_head_tail"], help="Stage 3 protein-selection strategy")
    parser.add_argument("--local_files_only", action="store_true", help="offline mode; do not access the HuggingFace network")
    parser.add_argument("--skip_stage1", action="store_true",
                        help="skip Stage 1 and reuse existing predictions from --stage1_csv")
    parser.add_argument("--stage1_csv", type=str, default="",
                        help="Stage 1 prediction CSV reused when Stage 1 is skipped")

    # ---- 调试 ----
    parser.add_argument("--debug", action="store_true",
                        help="write pipeline_run.log (full stdout) and "
                             "pipeline_timing.log (start/end times and durations per stage and overall)")

    return parser.parse_args()


class Tee:
    """debug 模式下将 stdout 同时写入终端与内容日志文件。"""

    def __init__(self, log_path):
        self.terminal = sys.__stdout__
        self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, data):
        self.terminal.write(data)
        self.log_file.write(data)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


def make_timing_logger(log_path):
    """返回计时日志函数: 每次调用写入一行带时间戳的记录。"""
    def log(msg):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{stamp}] {msg}\n")
    return log


def check_inputs(args):
    """启动前快速失败: 检查所有必需文件, 避免跑到一半才发现缺模型。"""
    required = [
        ("proteome_faa", Path(args.proteome_faa)),
        ("gff3", Path(args.gff3)),
        ("stage2_model_path", Path(args.stage2_model_path)),
        ("stage2_scaler_path", Path(args.stage2_scaler_path)),
        ("stage3_checkpoint_path", Path(args.stage3_checkpoint_path)),
        ("Stage1 script", STAGE1_SCRIPT),
        ("Stage2 script", STAGE2_SCRIPT),
        ("Stage3 script", STAGE3_SCRIPT),
    ]
    if args.skip_stage1:
        required.append(("stage1_csv(跳过模式)", Path(args.stage1_csv)))
    else:
        required.append(("stage1_model_dir", Path(args.stage1_model_dir)))
    missing = [(name, path) for name, path in required if not path.exists()]
    if missing:
        print("[ERROR] required files not found:")
        for name, path in missing:
            print(f"  - {name}: {path}")
        sys.exit(1)


def run_stage(name, cmd, timing_log=None):
    print(f"\n{'=' * 66}")
    print(f"[{name}] started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"command: {' '.join(str(c) for c in cmd)}")
    print("=" * 66, flush=True)
    if timing_log:
        timing_log(f"[{name}] 开始")
    t0 = time.time()
    if timing_log:
        # debug 模式: 捕获子进程输出, 经由 Tee 同时写入终端与内容日志
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env,
        )
        for line in proc.stdout:
            print(line, end="")
        proc.wait()
        returncode = proc.returncode
    else:
        result = subprocess.run([str(c) for c in cmd])
        returncode = result.returncode
    elapsed = time.time() - t0
    if returncode != 0:
        if timing_log:
            timing_log(f"[{name}] 失败 (exit code {returncode}), 耗时 {elapsed:.1f}s")
        print(f"[ERROR] {name} failed (exit code {returncode}); pipeline aborted.")
        sys.exit(returncode)
    print(f"[{name}] done in {elapsed:.1f}s")
    if timing_log:
        timing_log(f"[{name}] 结束, 耗时 {elapsed:.1f}s")


def build_final_report(stage2_csv, stage3_csv, stage3_input_dir, output_csv):
    """合并第二步簇信息与第三步产物预测, 生成簇级最终报告。"""
    import pandas as pd

    clusters = pd.read_csv(stage2_csv)
    if clusters.empty:
        pd.DataFrame(columns=[
            "Predicted_Cluster_ID", "contig_id", "bgc_start", "bgc_end",
            "n_genes", "gene_ids", "stage1_labels", "mean_edge_score",
            "product_type", "product_confidence",
        ]).to_csv(output_csv, index=False)
        print(f"\n[summary] no candidate BGC cluster found in Stage 2; empty result written to: {output_csv}")
        return pd.DataFrame()

    preds = pd.read_csv(stage3_csv)
    meta = pd.read_csv(stage3_input_dir / "metadata.csv")
    meta_cols = ["sample_id", "cluster_id", "contig_id", "bgc_start", "bgc_end", "protein_count"]
    merged = preds.merge(meta[meta_cols], on="sample_id", how="left")

    gene_agg = clusters.groupby("Predicted_Cluster_ID").agg(
        gene_ids=("ProteinID", lambda s: ",".join(map(str, s))),
        stage1_labels=("Stage1_Label", lambda s: ",".join(map(str, s))),
        n_genes=("ProteinID", "size"),
        mean_edge_score=("Cluster_Edge_Score", "mean"),
    ).reset_index()

    final = merged.merge(gene_agg, left_on="cluster_id", right_on="Predicted_Cluster_ID", how="left")
    prob_cols = [c for c in final.columns if c.startswith("prob_")]

    final = final[[
        "Predicted_Cluster_ID", "contig_id", "bgc_start", "bgc_end",
        "n_genes", "gene_ids", "stage1_labels", "mean_edge_score",
        "prediction", "confidence", "true_label", *prob_cols,
    ]].rename(columns={"prediction": "product_type", "confidence": "product_confidence"})

    final = final.sort_values(["contig_id", "bgc_start"]).reset_index(drop=True)
    final.to_csv(output_csv, index=False)
    return final


def main():
    args = parse_args()
    check_inputs(args)

    out_dir = Path(args.output_dir)
    s1_dir = out_dir / "stage1"
    s2_dir = out_dir / "stage2"
    s3_dir = out_dir / "stage3"
    for d in (s1_dir, s2_dir, s3_dir):
        d.mkdir(parents=True, exist_ok=True)

    s1_csv = s1_dir / "stage1_predictions.csv"
    s1_fasta = s1_dir / "predicted_bgc_genes.fasta"
    s2_csv = s2_dir / "predicted_complete_bgcs.csv"
    s3_input_dir = s3_dir / "product_inference_input"
    s3_csv = s3_dir / "product_predictions.csv"
    final_csv = out_dir / "final_bgc_predictions.csv"

    # ---------- debug 日志初始化 ----------
    tee = None
    timing_log = None
    pipeline_t0 = time.time()
    if args.debug:
        content_log_path = out_dir / "pipeline_run.log"
        timing_log_path = out_dir / "pipeline_timing.log"
        tee = Tee(content_log_path)
        sys.stdout = tee
        timing_log = make_timing_logger(timing_log_path)
        timing_log("流水线启动")
        timing_log(f"参数: {vars(args)}")
        print(f"[debug] content log: {content_log_path.resolve()}")
        print(f"[debug] timing log: {timing_log_path.resolve()}")

    try:
        _run_pipeline(args, s1_csv, s1_fasta, s2_csv, s3_csv, s3_input_dir,
                      final_csv, timing_log)
    finally:
        if timing_log:
            total = time.time() - pipeline_t0
            timing_log(f"流水线结束, 总耗时 {total:.1f}s")
        if tee is not None:
            sys.stdout = sys.__stdout__
            tee.close()


def _run_pipeline(args, s1_csv, s1_fasta, s2_csv, s3_csv, s3_input_dir,
                  final_csv, timing_log=None):

    print(f"PhytoBGCNet: three-stage plant BGC pipeline")
    print(f"proteome: {args.proteome_faa}")
    print(f"GFF3  : {args.gff3}")
    print(f"output directory: {Path(args.output_dir).resolve()}")

    # ---------- Stage 1: ESM-2 子基因分类 (可跳过) ----------
    if args.skip_stage1:
        s1_csv = Path(args.stage1_csv)
        print(f"\n[skip Stage 1] using existing predictions: {s1_csv}")
        if timing_log:
            timing_log("[Stage 1] 跳过 (--skip_stage1)")
    else:
        s1_cmd = [
            sys.executable, STAGE1_SCRIPT,
            "--model_dir", args.stage1_model_dir,
            "--input_fasta", args.proteome_faa,
            "--output_csv", s1_csv,
            "--save_fasta",
            "--output_fasta", s1_fasta,
            "--prob_threshold", args.prob_threshold,
            "--batch_size", args.stage1_batch_size,
            "--max_length", args.max_length,
        ]
        if args.local_files_only:
            s1_cmd.append("--local_files_only")
        run_stage("Stage 1/3 ESM-2 子基因分类", s1_cmd, timing_log)

    # ---------- Stage 2: GNN 组装完整 BGC ----------
    s2_cmd = [
        sys.executable, STAGE2_SCRIPT,
        "--model_path", args.stage2_model_path,
        "--scaler_path", args.stage2_scaler_path,
        "--esm2_csv", s1_csv,
        "--gff3_file", args.gff3,
        "--id_attribute", args.id_attribute,
        "--dist_threshold", args.dist_threshold,
        "--edge_threshold", args.edge_threshold,
        "--min_cluster_genes", args.min_cluster_genes,
        "--gap_split_bp", args.gap_split_bp,
        "--bridge_split_threshold", args.bridge_split_threshold,
        "--rescue_min_prob", args.rescue_min_prob,
        "--rescue_max_dist_bp", args.rescue_max_dist_bp,
        "--output_csv", s2_csv,
    ]
    if args.no_tail_trim:
        s2_cmd.append("--no_tail_trim")
    run_stage("Stage 2/3 GNN 组装完整 BGC", s2_cmd, timing_log)

    # ---------- Stage 3: 产物类型分类 ----------
    import pandas as pd
    clusters_df = pd.read_csv(s2_csv)
    n_clusters = clusters_df["Predicted_Cluster_ID"].nunique() if not clusters_df.empty else 0

    if n_clusters == 0:
        print("\n[notice] no candidate BGC cluster found in Stage 2; skipping Stage 3.")
        build_final_report(s2_csv, s3_csv if s3_csv.exists() else s2_csv, s3_input_dir, final_csv)
    else:
        s3_cmd = [
            sys.executable, STAGE3_SCRIPT,
            "--clusters_csv", s2_csv,
            "--proteome_faa", args.proteome_faa,
            "--checkpoint_path", args.stage3_checkpoint_path,
            "--output_csv", s3_csv,
            "--prepared_input_dir", s3_input_dir,
            "--batch_size", args.stage3_batch_size,
            "--max_protein_length", args.max_protein_length,
            "--max_proteins", args.max_proteins,
            "--protein_select_strategy", args.protein_select_strategy,
        ]
        if args.local_files_only:
            s3_cmd.append("--local_files_only")
        run_stage("Stage 3/3 产物类型分类", s3_cmd, timing_log)
        build_final_report(s2_csv, s3_csv, s3_input_dir, final_csv)

    # ---------- 汇总 ----------
    print(f"\n{'=' * 66}")
    print("pipeline finished; summary:")
    print(f"{'=' * 66}")
    s1_df = pd.read_csv(s1_csv)
    n_pos = int((s1_df["prediction"] != "non-bgc").sum())
    n_bio = int((s1_df["prediction"] == "biosynthetic").sum())
    print(f"  proteins            : {len(s1_df)}")
    print(f"  candidate BGC genes : {n_pos} (biosynthetic={n_bio}, other={n_pos - n_bio})")
    print(f"  predicted clusters  : {n_clusters}")
    if n_clusters > 0 and final_csv.exists():
        final_df = pd.read_csv(final_csv)
        if not final_df.empty and "product_type" in final_df.columns:
            print(f"  product types       :")
            for ptype, cnt in final_df["product_type"].value_counts().items():
                print(f"    - {ptype}: {cnt}")
    print(f"\nfinal report: {final_csv.resolve()}")
    print("output layout:")
    print(f"  {s1_csv}")
    print(f"  {s1_fasta}")
    print(f"  {s2_csv}")
    print(f"  {s3_csv}" + ("" if n_clusters == 0 else ""))
    print(f"  {final_csv}")


if __name__ == "__main__":
    main()
