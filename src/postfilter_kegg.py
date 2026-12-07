"""
postfilter_kegg.py

STATUS: optional utility — not part of the released PhytoBGCNet pipeline.
This module implements an experimental KEGG-pathway blacklist post-filter intended to
reduce false positives. It is retained for reference and future use, but is currently
disabled in the published workflow.

KEGG pathway 黑名单后过滤：读取 ESM-2 预测 CSV + KofamScan mapper 输出，
对中等置信度且命中明确非 BGC KEGG pathway 的假阳性进行否决。

逻辑：
  - 高置信区间 (prob >= high_threshold)：不动，KEGG 黑名单不干预
  - 中等置信区间 (low_threshold <= prob < high_threshold)：
    命中白名单 pathway → 保护，不否决
    命中黑名单 pathway 且未命中白名单 → final_prediction 标记为 non-bgc
  - 无 KO 注释或无 pathway 映射：不否决

使用方法：
  python src/postfilter_kegg.py \
      --esm2_csv predictions.csv \
      --kofam_mapper candidates_kofam.tsv \
      --ko_pathway kegg/ko_pathway.tsv \
      --pathway_list kegg/pathway_list.tsv \
      --blacklist_txt kegg/blacklist/kegg_pathway_blacklist.txt \
      --whitelist_txt kegg/blacklist/kegg_pathway_whitelist.txt \
      --output_csv predictions_kegg_filtered.csv \
      --high_threshold 0.85 \
      --low_threshold 0.5
"""
import argparse
from collections import defaultdict

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="KEGG pathway 黑名单后过滤：降低 ESM-2 假阳性")
    parser.add_argument(
        "--esm2_csv", type=str, required=True,
        help="ESM-2 推理输出 CSV，需含 id, prediction, prob_non_bgc, prob_biosynthetic, prob_other"
    )
    parser.add_argument(
        "--kofam_mapper", type=str, required=True,
        help="KofamScan -f mapper 或 mapper-oneline 输出文件"
    )
    parser.add_argument(
        "--ko_pathway", type=str, required=True,
        help="KEGG KO 到 pathway 映射表，例如 kegg/ko_pathway.tsv"
    )
    parser.add_argument(
        "--pathway_list", type=str, required=True,
        help="KEGG pathway 名称表，例如 kegg/pathway_list.tsv"
    )
    parser.add_argument(
        "--blacklist_txt", type=str, required=True,
        help="KEGG pathway 黑名单文件"
    )
    parser.add_argument(
        "--whitelist_txt", type=str, required=True,
        help="KEGG pathway 白名单文件"
    )
    parser.add_argument(
        "--output_csv", type=str, default="predictions_kegg_filtered.csv",
        help="过滤后的输出 CSV"
    )
    parser.add_argument(
        "--high_threshold", type=float, default=0.85,
        help="高置信区间阈值：prob >= 该值时不受 KEGG 黑名单影响"
    )
    parser.add_argument(
        "--low_threshold", type=float, default=0.5,
        help="正样本最低置信度：prob < 该值不参与黑名单否决"
    )
    return parser.parse_args()


def normalize_ko(value: str) -> str:
    value = str(value).strip()
    if value.startswith("ko:"):
        value = value.split(":", 1)[1]
    return value


def normalize_pathway(value: str) -> str:
    value = str(value).strip()
    if value.startswith("path:"):
        value = value.split(":", 1)[1]
    if value.startswith("ko") and len(value) == 7:
        value = "map" + value[2:]
    return value


def load_kofam_mapper(path: str) -> dict:
    protein_to_kos = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            protein_id = parts[0].strip()
            for ko in parts[1:]:
                ko = normalize_ko(ko)
                if ko.startswith("K"):
                    protein_to_kos[protein_id].add(ko)
    return protein_to_kos


def load_ko_pathway(path: str) -> dict:
    ko_to_pathways = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            ko = normalize_ko(parts[0])
            pathway = normalize_pathway(parts[1])
            if ko.startswith("K") and pathway.startswith("map"):
                ko_to_pathways[ko].add(pathway)
    return ko_to_pathways


def load_pathway_names(path: str) -> dict:
    names = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                names[normalize_pathway(parts[0])] = parts[1]
    return names


def load_rule_file(path: str) -> dict:
    rules = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            pathway = normalize_pathway(parts[0])
            rules[pathway] = {
                "name": parts[1] if len(parts) >= 2 else "",
                "reason": parts[2] if len(parts) >= 3 else "",
            }
    return rules


def get_predicted_positive_prob(row) -> float:
    pred = row["prediction"]
    if pred == "non-bgc":
        return row["prob_non_bgc"]
    return row[f"prob_{pred}"]


def format_pathways(pathways, pathway_names, rule_map=None):
    values = []
    for pathway in sorted(pathways):
        name = pathway_names.get(pathway, "")
        reason = ""
        if rule_map and pathway in rule_map:
            name = rule_map[pathway].get("name") or name
            reason = rule_map[pathway].get("reason", "")
        if reason:
            values.append(f"{pathway}({name};{reason})")
        elif name:
            values.append(f"{pathway}({name})")
        else:
            values.append(pathway)
    return ",".join(values)


def main():
    args = parse_args()

    df = pd.read_csv(args.esm2_csv)
    required_cols = {"id", "prediction", "prob_non_bgc", "prob_biosynthetic", "prob_other"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"ESM-2 CSV 缺少列: {missing}")

    protein_to_kos = load_kofam_mapper(args.kofam_mapper)
    ko_to_pathways = load_ko_pathway(args.ko_pathway)
    pathway_names = load_pathway_names(args.pathway_list)
    blacklist = load_rule_file(args.blacklist_txt)
    whitelist = load_rule_file(args.whitelist_txt)

    df["original_prediction"] = df["prediction"]
    df["original_pred_prob"] = df.apply(get_predicted_positive_prob, axis=1)
    df["kegg_kos"] = ""
    df["kegg_pathways"] = ""
    df["kegg_blacklist_hits"] = ""
    df["kegg_whitelist_hits"] = ""
    df["postfilter_kegg_decision"] = "keep"
    df["postfilter_kegg_reason"] = ""
    df["final_prediction"] = df["prediction"]

    original_positive_mask = df["prediction"].isin(["biosynthetic", "other"])
    original_selected_mask = original_positive_mask & (df["original_pred_prob"] >= args.low_threshold)

    n_with_ko = 0
    n_positive_with_blacklist = 0
    n_positive_with_whitelist = 0
    n_vetoed = 0

    for idx, row in df.iterrows():
        protein_id = row["id"]
        kos = protein_to_kos.get(protein_id, set())
        if kos:
            n_with_ko += 1
            df.at[idx, "kegg_kos"] = ",".join(sorted(kos))

        pathways = set()
        for ko in kos:
            pathways.update(ko_to_pathways.get(ko, set()))

        if pathways:
            df.at[idx, "kegg_pathways"] = format_pathways(pathways, pathway_names)

        blacklist_hits = pathways & set(blacklist)
        whitelist_hits = pathways & set(whitelist)

        if blacklist_hits:
            df.at[idx, "kegg_blacklist_hits"] = format_pathways(blacklist_hits, pathway_names, blacklist)
        if whitelist_hits:
            df.at[idx, "kegg_whitelist_hits"] = format_pathways(whitelist_hits, pathway_names, whitelist)

        if row["prediction"] == "non-bgc":
            continue

        prob = row["original_pred_prob"]
        if prob < args.low_threshold:
            continue

        if blacklist_hits:
            n_positive_with_blacklist += 1
        if whitelist_hits:
            n_positive_with_whitelist += 1

        if prob >= args.high_threshold:
            continue

        if whitelist_hits:
            df.at[idx, "postfilter_kegg_decision"] = "protect"
            df.at[idx, "postfilter_kegg_reason"] = "kegg_whitelist_hit"
            continue

        if blacklist_hits:
            df.at[idx, "prediction"] = "non-bgc"
            df.at[idx, "final_prediction"] = "non-bgc"
            df.at[idx, "postfilter_kegg_decision"] = "veto"
            df.at[idx, "postfilter_kegg_reason"] = "kegg_blacklist_hit"
            n_vetoed += 1

    df.to_csv(args.output_csv, index=False)

    final_positive_mask = df["final_prediction"].isin(["biosynthetic", "other"])

    print("\n=== KEGG pathway 黑名单后过滤报告 ===")
    print(f"总蛋白数: {len(df)}")
    print(f"有 KO 注释蛋白数: {n_with_ko}")
    print(f"ESM-2 原始正样本数(prob >= {args.low_threshold}): {int(original_selected_mask.sum())}")
    print(f"原始正样本中命中 KEGG 黑名单数: {n_positive_with_blacklist}")
    print(f"原始正样本中命中 KEGG 白名单数: {n_positive_with_whitelist}")
    print(f"KEGG 黑名单否决数: {n_vetoed}")
    print(f"过滤后正样本数: {int(final_positive_mask.sum())}")
    print(f"结果已保存: {args.output_csv}")

    vetoed_df = df[df["postfilter_kegg_decision"] == "veto"]
    if len(vetoed_df) > 0:
        print("\n--- 被 KEGG 否决的前 20 个样本 ---")
        cols = [
            "id", "original_prediction", "original_pred_prob",
            "prob_biosynthetic", "prob_other", "kegg_kos", "kegg_blacklist_hits"
        ]
        print(vetoed_df[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
