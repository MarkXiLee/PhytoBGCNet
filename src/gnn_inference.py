import os

if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.data import Data
import pickle
from gnn_train import GATBGC
from prepare_gnn_inference import parse_gff3


def parse_args():
    parser = argparse.ArgumentParser(description="Infer complete BGCs by edge-classifying candidate BGC sub-genes")
    parser.add_argument("--model_path", type=str, default="checkpoints/gnn/best_gat_edge_model.pth", help="Trained edge-classification GNN model path")
    parser.add_argument("--scaler_path", type=str, default="dataset/gnn/scaler.pkl", help="Fitted scaler for feature normalization")
    parser.add_argument("--esm2_csv", type=str, required=True, help="Input CSV from stage-1 model inference")
    parser.add_argument("--gff3_file", type=str, required=True, help="Input GFF/GFF3 file containing gene coordinates")
    parser.add_argument("--id_attribute", type=str, default="protein_id", help="GFF attribute used to match ProteinID")
    parser.add_argument("--dist_threshold", type=int, default=50000, help="Distance threshold to create candidate edges")
    parser.add_argument("--edge_threshold", type=float, default=0.6, help="Minimum same-cluster edge probability")
    parser.add_argument("--candidate_label_col", type=str, default="prediction", help="Column containing stage-1 class labels")
    parser.add_argument("--candidate_labels", type=str, default="biosynthetic,other", help="Comma-separated stage-1 labels kept as candidate BGC sub-genes")
    parser.add_argument("--min_cluster_genes", type=int, default=2, help="Minimum candidate genes in an output cluster")
    parser.add_argument("--no_tail_trim", action="store_true", help="disable iterative trimming of terminal other-labelled genes (enabled by default)")
    parser.add_argument("--gap_split_bp", type=int, default=25000, help="split a cluster when the gap between adjacent genes exceeds this value in bp (0 = disabled)")
    parser.add_argument("--bridge_split_threshold", type=float, default=0.8, help="recursively cut bridge edges below this weight inside a connected component, suppressing dense-flank over-extension (0 = disabled)")
    parser.add_argument("--rescue_min_prob", type=float, default=0.85, help="singleton rescue: unassigned candidate genes with biosynthetic probability at or above this value may be attached to the nearest cluster (0 = disable rescue)")
    parser.add_argument("--rescue_max_dist_bp", type=int, default=50000, help="singleton rescue: maximum allowed distance to the nearest cluster in bp (0 = disable rescue)")
    parser.add_argument("--output_csv", type=str, default="predicted_complete_bgcs.csv", help="Output file containing final BGC clusters")
    return parser.parse_args()


def is_missing(value):
    return pd.isna(value) or str(value).strip() == ""


def get_stage1_label(row):
    if "Stage1_Label" in row and not is_missing(row["Stage1_Label"]):
        return row["Stage1_Label"]
    if "prediction" in row and not is_missing(row["prediction"]):
        return row["prediction"]
    probs = [row.get("Prob_non_bgc", 0.0), row.get("Prob_biosynthetic", 0.0), row.get("Prob_other", 0.0)]
    return ["non-bgc", "biosynthetic", "other"][int(np.argmax(probs))]


def ensure_probability_columns(df):
    if {"Prob_non_bgc", "Prob_biosynthetic", "Prob_other"}.issubset(df.columns):
        return df

    if "prediction" not in df.columns and "Stage1_Label" not in df.columns:
        raise ValueError("Stage-1 CSV must contain probability columns or a prediction/Stage1_Label column.")

    labels = df.apply(get_stage1_label, axis=1)
    df["Prob_non_bgc"] = (labels == "non-bgc").astype(float)
    df["Prob_biosynthetic"] = (labels == "biosynthetic").astype(float)
    df["Prob_other"] = (labels == "other").astype(float)
    return df


def build_node_features(group):
    features = []
    for _, row in group.iterrows():
        feat = [
            row.get("Prob_non_bgc", 0.0),
            row.get("Prob_biosynthetic", 0.0),
            row.get("Prob_other", 0.0),
            row.get("Length_norm", 0.0),
        ]
        if "Strand" in row:
            feat.append(1.0 if row["Strand"] == "+" else -1.0)
        features.append(feat)
    return torch.tensor(features, dtype=torch.float)


def build_inference_graphs(df, dist_threshold, scaler, candidate_label_col, candidate_labels):
    print("Building candidate edge-classification graphs...")

    df = df.copy()
    df = ensure_probability_columns(df)
    df["Length"] = df["End"] - df["Start"]
    df["Length_norm"] = scaler.transform(df[["Length"]])

    if candidate_label_col not in df.columns:
        df[candidate_label_col] = df.apply(get_stage1_label, axis=1)

    candidate_labels = {label.strip() for label in candidate_labels if label.strip()}
    df = df[df[candidate_label_col].isin(candidate_labels)].copy()

    graphs = []
    for contig, group in df.groupby("Contig_ID"):
        group = group.sort_values("Start").reset_index(drop=True)
        n = len(group)
        if n == 0:
            continue

        edge_index = []
        edge_attr = []
        starts = group["Start"].values
        ends = group["End"].values
        strands = group["Strand"].values if "Strand" in group.columns else np.array([None] * n)

        for i in range(n):
            for j in range(i + 1, n):
                dist = max(0, starts[j] - ends[i])
                if dist > dist_threshold:
                    break
                same_strand = 1.0 if strands[i] == strands[j] else 0.0
                attrs = [dist / max(dist_threshold, 1), same_strand]
                edge_index.append([i, j])
                edge_attr.append(attrs)
                edge_index.append([j, i])
                edge_attr.append(attrs)

        if len(edge_index) == 0:
            continue

        data = Data(
            x=build_node_features(group),
            edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float),
        )
        data.protein_ids = group["ProteinID"].values.tolist()
        data.contig_id = contig
        data.starts = starts.tolist()
        data.ends = ends.tolist()
        data.stage1_labels = group[candidate_label_col].values.tolist()
        data.prob_biosynthetic = group["Prob_biosynthetic"].values.tolist()
        graphs.append(data)

    return graphs


def trim_other_tails(nodes_sorted, stage1_labels):
    """从两端迭代修剪 Stage1 标签为 other 的边缘基因"""
    start, end = 0, len(nodes_sorted)
    while start < end and str(stage1_labels[nodes_sorted[start]]).strip().lower() == "other":
        start += 1
    while end > start and str(stage1_labels[nodes_sorted[end - 1]]).strip().lower() == "other":
        end -= 1
    return nodes_sorted[start:end]


def split_by_gap(nodes_sorted, starts, ends, gap_split_bp):
    """在相邻基因间隙 > gap_split_bp 处强制切分，返回子块列表"""
    if gap_split_bp <= 0 or len(nodes_sorted) <= 1:
        return [list(nodes_sorted)]
    blocks, current = [], [nodes_sorted[0]]
    for prev, nxt in zip(nodes_sorted, nodes_sorted[1:]):
        if starts[nxt] - ends[prev] > gap_split_bp:
            blocks.append(current)
            current = [nxt]
        else:
            current.append(nxt)
    blocks.append(current)
    return blocks


def postprocess_component(comp_nodes, starts, ends, stage1_labels, trim_tails, gap_split_bp):
    """生产配置后处理: other 尾巴修剪 + 基因间隙切割"""
    nodes = list(comp_nodes)
    if trim_tails:
        nodes = trim_other_tails(nodes, stage1_labels)
    if not nodes:
        return []
    return split_by_gap(nodes, starts, ends, gap_split_bp)


def split_weak_bridges(nodes, graph, bridge_threshold):
    """在权重 < bridge_threshold 的最弱桥边(割边)处递归二分连通分量, 返回节点块列表"""
    if bridge_threshold <= 0 or len(nodes) <= 1:
        return [list(nodes)]
    sub = graph.subgraph(nodes)
    weak = [
        (u, v) for u, v in nx.bridges(sub)
        if sub[u][v].get("weight", 1.0) < bridge_threshold
    ]
    if not weak:
        return [list(nodes)]
    u, v = min(weak, key=lambda e: sub[e[0]][e[1]]["weight"])
    sub = nx.Graph(sub)
    sub.remove_edge(u, v)
    blocks = []
    for comp in nx.connected_components(sub):
        blocks.extend(split_weak_bridges(list(comp), graph, bridge_threshold))
    return blocks


def weakest_bridge_score(nodes, graph):
    """块内最弱桥边(割边)的权重, 无桥边返回 None"""
    if len(nodes) <= 1:
        return None
    sub = graph.subgraph(nodes)
    scores = [sub[u][v].get("weight", 1.0) for u, v in nx.bridges(sub)]
    return float(min(scores)) if scores else None


def rescue_isolated_genes(final_blocks, used_nodes, starts, ends, stage1_labels, prob_biosynthetic, rescue_min_prob, rescue_max_dist_bp):
    """孤立基因拯救: 未进入任何簇的高置信 biosynthetic 候选基因, 若在 rescue_max_dist_bp
    范围内存在已输出簇, 则挂入最近的簇。返回被拯救的节点索引集合。"""
    rescued = set()
    if rescue_min_prob <= 0 or rescue_max_dist_bp <= 0 or not final_blocks:
        return rescued
    for idx in range(len(starts)):
        if idx in used_nodes:
            continue
        if str(stage1_labels[idx]).strip().lower() != "biosynthetic":
            continue
        if prob_biosynthetic[idx] < rescue_min_prob:
            continue
        best_block, best_gap = None, None
        for block in final_blocks:
            b_start = min(starts[i] for i in block)
            b_end = max(ends[i] for i in block)
            gap = max(0, b_start - ends[idx], starts[idx] - b_end)
            if gap <= rescue_max_dist_bp and (best_gap is None or gap < best_gap):
                best_block, best_gap = block, gap
        if best_block is not None:
            best_block.append(idx)
            used_nodes.add(idx)
            rescued.add(idx)
    return rescued


@torch.no_grad()
def infer_and_cluster_bgcs(model, graphs, device, edge_threshold, min_cluster_genes, trim_tails=True, gap_split_bp=25000, bridge_split_threshold=0.8, rescue_min_prob=0.85, rescue_max_dist_bp=50000):
    model.eval()
    all_clusters = []
    global_cluster_id = 1

    for data in graphs:
        data = data.to(device)
        logits = model(data.x, data.edge_index, data.edge_attr)
        same_cluster_probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        edges = data.edge_index.cpu().numpy()

        graph = nx.Graph()
        graph.add_nodes_from(range(data.num_nodes))
        edge_scores = {}

        for idx, prob in enumerate(same_cluster_probs):
            if prob < edge_threshold:
                continue
            u = int(edges[0, idx])
            v = int(edges[1, idx])
            key = tuple(sorted((u, v)))
            edge_scores[key] = max(edge_scores.get(key, 0.0), float(prob))

        for (u, v), prob in edge_scores.items():
            graph.add_edge(u, v, weight=prob)

        final_blocks = []  # (nodes, n_subblocks, component_score)
        used_nodes = set()

        for component in nx.connected_components(graph):
            comp_nodes = sorted(component, key=lambda idx: data.starts[idx])
            if len(comp_nodes) < min_cluster_genes:
                continue

            component_edges = [edge_scores[tuple(sorted((u, v)))] for u, v in graph.subgraph(comp_nodes).edges]
            component_score = float(np.mean(component_edges)) if component_edges else 1.0

            blocks = []
            for bridge_block in split_weak_bridges(comp_nodes, graph, bridge_split_threshold):
                bridge_block = sorted(bridge_block, key=lambda idx: data.starts[idx])
                blocks.extend(postprocess_component(
                    bridge_block, data.starts, data.ends, data.stage1_labels,
                    trim_tails=trim_tails, gap_split_bp=gap_split_bp,
                ))

            blocks = [b for b in blocks if len(b) >= min_cluster_genes]
            for b in blocks:
                final_blocks.append((list(b), len(blocks), component_score))
                used_nodes.update(b)

        prob_biosynthetic = getattr(data, "prob_biosynthetic", None)
        if prob_biosynthetic is None:
            prob_biosynthetic = data.x[:, 1].cpu().tolist()
        block_node_lists = [b for b, _, _ in final_blocks]
        rescued = rescue_isolated_genes(
            block_node_lists, used_nodes, data.starts, data.ends, data.stage1_labels,
            prob_biosynthetic, rescue_min_prob, rescue_max_dist_bp,
        )

        for block, n_subblocks, component_score in final_blocks:
            block = sorted(block, key=lambda idx: data.starts[idx])
            cluster_name = f"Pred_Cluster_{global_cluster_id:04d}"
            cluster_start = min(data.starts[idx] for idx in block)
            cluster_end = max(data.ends[idx] for idx in block)
            block_edges = [edge_scores[tuple(sorted((u, v)))] for u, v in graph.subgraph(block).edges]
            cluster_score = float(np.mean(block_edges)) if block_edges else component_score
            weakest_bridge = weakest_bridge_score(block, graph)

            for node_idx in block:
                all_clusters.append({
                    "ProteinID": data.protein_ids[node_idx],
                    "Contig_ID": data.contig_id,
                    "Start": data.starts[node_idx],
                    "End": data.ends[node_idx],
                    "Stage1_Label": data.stage1_labels[node_idx],
                    "Predicted_Cluster_ID": cluster_name,
                    "Cluster_Start": cluster_start,
                    "Cluster_End": cluster_end,
                    "Cluster_Edge_Score": cluster_score,
                    "N_Subblocks": n_subblocks,
                    "Weakest_Bridge_Score": weakest_bridge if weakest_bridge is not None else "",
                    "Rescued": node_idx in rescued,
                })

            global_cluster_id += 1

    return pd.DataFrame(all_clusters)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading stage-1 predictions from {args.esm2_csv}...")
    esm2_df = pd.read_csv(args.esm2_csv)
    if "id" in esm2_df.columns and "ProteinID" not in esm2_df.columns:
        esm2_df = esm2_df.rename(columns={"id": "ProteinID"})

    print(f"Loading GFF3 annotations from {args.gff3_file}...")
    gff3_df = parse_gff3(args.gff3_file, args.id_attribute)
    if gff3_df.empty:
        raise ValueError("Could not extract any valid features from GFF3. Please check your GFF3 format and --id_attribute.")

    print("Merging candidate predictions with coordinates...")
    df = pd.merge(esm2_df, gff3_df, on="ProteinID", how="inner")
    if df.empty:
        raise ValueError("Merged dataset is empty. ProteinIDs in stage-1 CSV do not match GFF3.")

    missing = len(esm2_df) - len(df)
    if missing > 0:
        print(f"Warning: {missing} proteins from stage-1 predictions were not found in the GFF3 file.")

    print(f"Loading scaler from {args.scaler_path}...")
    with open(args.scaler_path, "rb") as f:
        scaler = pickle.load(f)

    graphs = build_inference_graphs(
        df,
        args.dist_threshold,
        scaler,
        args.candidate_label_col,
        args.candidate_labels.split(","),
    )
    if not graphs:
        empty_df = pd.DataFrame(columns=["ProteinID", "Contig_ID", "Start", "End", "Stage1_Label", "Predicted_Cluster_ID", "Cluster_Start", "Cluster_End", "Cluster_Edge_Score", "N_Subblocks", "Weakest_Bridge_Score", "Rescued"])
        empty_df.to_csv(args.output_csv, index=False)
        print("No candidate edges were found. Empty result saved.")
        return

    in_channels = graphs[0].x.size(1)
    edge_attr_channels = graphs[0].edge_attr.size(1)
    model = GATBGC(in_channels=in_channels, hidden_channels=64, heads=4, edge_attr_channels=edge_attr_channels).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))

    print("Running edge inference and connected-component clustering...")
    print(f"post-processing: tail_trim={'on' if not args.no_tail_trim else 'off'}, gap_split={args.gap_split_bp}bp, bridge_split_threshold={args.bridge_split_threshold}, rescue(prob>={args.rescue_min_prob}, <={args.rescue_max_dist_bp}bp)")
    results_df = infer_and_cluster_bgcs(
        model, graphs, device, args.edge_threshold, args.min_cluster_genes,
        trim_tails=not args.no_tail_trim, gap_split_bp=args.gap_split_bp,
        bridge_split_threshold=args.bridge_split_threshold,
        rescue_min_prob=args.rescue_min_prob, rescue_max_dist_bp=args.rescue_max_dist_bp,
    )

    if results_df.empty:
        results_df = pd.DataFrame(columns=["ProteinID", "Contig_ID", "Start", "End", "Stage1_Label", "Predicted_Cluster_ID", "Cluster_Start", "Cluster_End", "Cluster_Edge_Score", "N_Subblocks", "Weakest_Bridge_Score", "Rescued"])

    results_df.to_csv(args.output_csv, index=False)
    cluster_count = results_df["Predicted_Cluster_ID"].nunique() if not results_df.empty else 0
    print(f"Extracted {cluster_count} candidate BGC clusters.")
    print(f"Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()
