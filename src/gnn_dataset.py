import os
import argparse
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
import pickle
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description="Convert candidate BGC genes to PyTorch Geometric edge-classification graphs")
    parser.add_argument("--csv_file", type=str, default="dataset/processed/gnn_dataset_ready.csv", help="Input CSV dataset")
    parser.add_argument("--output_dir", type=str, default="dataset/gnn", help="Directory to save graph data")
    parser.add_argument("--dist_threshold", type=int, default=50000, help="Distance threshold (bp) to create an edge between candidate genes")
    parser.add_argument("--candidate_label_col", type=str, default="Stage1_Label", help="Column containing stage-1 class labels")
    parser.add_argument("--candidate_labels", type=str, default="biosynthetic,other", help="Comma-separated stage-1 labels kept as candidate BGC sub-genes")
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


def build_graphs(df, dist_threshold, candidate_label_col, candidate_labels):
    print("Building candidate edge-classification graph topology...")

    df = df.copy()
    df["Length"] = df["End"] - df["Start"]

    scaler = StandardScaler()
    df["Length_norm"] = scaler.fit_transform(df[["Length"]])

    if candidate_label_col not in df.columns:
        df[candidate_label_col] = df.apply(get_stage1_label, axis=1)

    candidate_labels = {label.strip() for label in candidate_labels if label.strip()}
    df = df[df[candidate_label_col].isin(candidate_labels)].copy()

    graphs = []
    grouped = df.groupby("Contig_ID")

    for contig, group in grouped:
        group = group.sort_values("Start").reset_index(drop=True)
        n = len(group)
        if n == 0:
            continue

        x = build_node_features(group)
        edge_index = []
        edge_attr = []
        edge_label = []
        starts = group["Start"].values
        ends = group["End"].values
        strands = group["Strand"].values if "Strand" in group.columns else np.array([None] * n)
        cluster_ids = group.get("Cluster_ID", pd.Series([None] * n)).values

        for i in range(n):
            for j in range(i + 1, n):
                dist = max(0, starts[j] - ends[i])
                if dist > dist_threshold:
                    break

                same_cluster = (
                    not is_missing(cluster_ids[i])
                    and not is_missing(cluster_ids[j])
                    and str(cluster_ids[i]) == str(cluster_ids[j])
                )
                same_strand = 1.0 if strands[i] == strands[j] else 0.0
                attrs = [dist / max(dist_threshold, 1), same_strand]

                edge_index.append([i, j])
                edge_attr.append(attrs)
                edge_label.append(1 if same_cluster else 0)
                edge_index.append([j, i])
                edge_attr.append(attrs)
                edge_label.append(1 if same_cluster else 0)

        if len(edge_index) == 0:
            continue

        data = Data(
            x=x,
            edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float),
            edge_label=torch.tensor(edge_label, dtype=torch.long),
        )
        data.protein_ids = group["ProteinID"].values.tolist()
        data.contig_id = contig
        data.starts = starts.tolist()
        data.ends = ends.tolist()
        data.cluster_ids = cluster_ids.tolist()
        data.stage1_labels = group[candidate_label_col].values.tolist()
        if "Split" in group.columns:
            data.split = group["Split"].mode().iloc[0]
        graphs.append(data)

    return graphs, scaler


def main():
    args = parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    print(f"Loading dataset from {args.csv_file}...")
    df = pd.read_csv(args.csv_file)

    candidate_labels = args.candidate_labels.split(",")
    graphs, scaler = build_graphs(df, args.dist_threshold, args.candidate_label_col, candidate_labels)

    print(f"Constructed {len(graphs)} contig candidate graphs.")
    total_nodes = sum(g.num_nodes for g in graphs)
    total_edges = sum(g.num_edges for g in graphs)
    positive_edges = sum(int(g.edge_label.sum()) for g in graphs)
    print(f"Total Candidate Nodes: {total_nodes}")
    print(f"Total Directed Candidate Edges: {total_edges}")
    print(f"Positive Same-Cluster Directed Edges: {positive_edges}")

    out_graphs_path = os.path.join(args.output_dir, "graphs.pt")
    out_scaler_path = os.path.join(args.output_dir, "scaler.pkl")

    torch.save(graphs, out_graphs_path)
    with open(out_scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Saved PyG graphs to {out_graphs_path}")


if __name__ == "__main__":
    main()
