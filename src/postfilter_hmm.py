"""
postfilter_hmm.py

STATUS: optional utility — not part of the released PhytoBGCNet pipeline.
This module implements an experimental Pfam-blacklist post-filter intended to reduce
false positives. It is retained for reference and future use, but is currently
disabled in the published workflow.

Pfam 黑名单后过滤：读取 ESM-2 预测 CSV + hmmscan tblout，对中等置信度假阳性进行否决。

逻辑：
  - 高置信区间 (prob >= high_threshold)：不动，Pfam 黑名单不干预
  - 中等置信区间 (low_threshold <= prob < high_threshold)：
    命中黑名单 Pfam → final_prediction 标记为 non-bgc
  - 低置信区间 (prob < low_threshold)：不作为正样本，由用户阈值控制

使用方法：
  python src/postfilter_hmm.py \
      --esm2_csv predictions.csv \
      --hmmscan_tbl candidates_vs_blacklist.tbl \
      --output_csv predictions_filtered.csv \
      --blacklist_txt hmm/pfam_blacklist.txt \
      --high_threshold 0.85 \
      --low_threshold 0.5
"""
import argparse
from collections import defaultdict

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pfam 黑名单 HMM 后过滤：降低 ESM-2 假阳性"
    )
    parser.add_argument(
        "--esm2_csv", type=str, required=True,
        help="ESM-2 推理输出的 CSV（需含 id, prediction, prob_non_bgc, prob_biosynthetic, prob_other）"
    )
    parser.add_argument(
        "--hmmscan_tbl", type=str, required=True,
        help="hmmscan --tblout 输出文件"
    )
    parser.add_argument(
        "--output_csv", type=str, default="predictions_filtered.csv",
        help="过滤后的输出 CSV"
    )
    parser.add_argument(
        "--high_threshold", type=float, default=0.85,
        help="高置信区间阈值：prob >= 该值时不受黑名单影响（默认 0.85）"
    )
    parser.add_argument(
        "--low_threshold", type=float, default=0.5,
        help="正样本最低置信度：prob < 该值不参与黑名单否决（默认 0.5）"
    )
    parser.add_argument(
        "--blacklist_txt", type=str, default=None,
        help="黑名单 Pfam 清单文件（可选，用于在报告中显示命中的家族名）"
    )
    return parser.parse_args()


def parse_hmmscan_tblout(tbl_path: str) -> dict:
    """解析 hmmscan --tblout 输出，返回 {protein_id: {PF_id}}。"""
    hits = defaultdict(set)
    with open(tbl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            target_acc = parts[1]
            query_name = parts[2]
            pfam_id = target_acc.split(".")[0]
            hits[query_name].add(pfam_id)
    return hits


def load_blacklist(blacklist_path: str = None) -> dict:
    """加载黑名单清单，返回 {PF_id: {name, reason}}。"""
    if blacklist_path is None:
        return {}

    mapping = {}
    with open(blacklist_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                mapping[parts[0]] = {
                    "name": parts[1],
                    "reason": parts[2] if len(parts) >= 3 else "",
                }
    return mapping


def get_predicted_positive_prob(row) -> float:
    pred = row["prediction"]
    if pred == "non-bgc":
        return row["prob_non_bgc"]
    return row[f"prob_{pred}"]


def format_hit(hit_pfams, blacklist_map):
    formatted = []
    for pfam_id in sorted(hit_pfams):
        meta = blacklist_map.get(pfam_id, {})
        name = meta.get("name", "?")
        reason = meta.get("reason", "")
        if reason:
            formatted.append(f"{pfam_id}({name};{reason})")
        else:
            formatted.append(f"{pfam_id}({name})")
    return ",".join(formatted)


def main():
    args = parse_args()

    df = pd.read_csv(args.esm2_csv)
    required_cols = {"id", "prediction", "prob_non_bgc", "prob_biosynthetic", "prob_other"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"ESM-2 CSV 缺少列: {missing}")

    hmm_hits = parse_hmmscan_tblout(args.hmmscan_tbl)
    blacklist_map = load_blacklist(args.blacklist_txt)
    blacklist_ids = set(blacklist_map) if blacklist_map else None

    df["original_prediction"] = df["prediction"]
    df["original_pred_prob"] = df.apply(get_predicted_positive_prob, axis=1)
    df["pfam_blacklist_hits"] = ""
    df["postfilter_decision"] = "keep"
    df["postfilter_reason"] = ""
    df["final_prediction"] = df["prediction"]

    original_positive_mask = df["prediction"].isin(["biosynthetic", "other"])
    original_selected_mask = original_positive_mask & (df["original_pred_prob"] >= args.low_threshold)

    n_vetoed = 0
    n_positive_with_blacklist_hit = 0

    for idx, row in df.iterrows():
        pred = row["prediction"]
        protein_id = row["id"]

        hit_pfams = hmm_hits.get(protein_id, set())
        if blacklist_ids is not None:
            hit_pfams = hit_pfams & blacklist_ids

        if hit_pfams:
            df.at[idx, "pfam_blacklist_hits"] = format_hit(hit_pfams, blacklist_map)

        if pred == "non-bgc":
            continue

        prob = row["original_pred_prob"]
        if prob < args.low_threshold:
            continue

        if hit_pfams:
            n_positive_with_blacklist_hit += 1

        if prob >= args.high_threshold:
            continue

        if hit_pfams:
            df.at[idx, "prediction"] = "non-bgc"
            df.at[idx, "final_prediction"] = "non-bgc"
            df.at[idx, "postfilter_decision"] = "veto"
            df.at[idx, "postfilter_reason"] = "pfam_blacklist_hit"
            n_vetoed += 1

    df.to_csv(args.output_csv, index=False)

    final_positive_mask = df["final_prediction"].isin(["biosynthetic", "other"])

    print("\n=== Pfam 黑名单后过滤报告 ===")
    print(f"总蛋白数: {len(df)}")
    print(f"hmmscan 命中黑名单蛋白数: {sum(df['pfam_blacklist_hits'] != '')}")
    print(f"ESM-2 原始正样本数(prob >= {args.low_threshold}): {int(original_selected_mask.sum())}")
    print(f"原始正样本中命中黑名单数: {n_positive_with_blacklist_hit}")
    print(f"黑名单否决数: {n_vetoed}")
    print(f"过滤后正样本数: {int(final_positive_mask.sum())}")
    print(f"结果已保存: {args.output_csv}")

    vetoed_df = df[df["postfilter_decision"] == "veto"]
    if len(vetoed_df) > 0:
        print("\n--- 被否决的前 20 个样本 ---")
        cols = [
            "id", "original_prediction", "original_pred_prob",
            "prob_biosynthetic", "prob_other", "pfam_blacklist_hits"
        ]
        print(vetoed_df[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
