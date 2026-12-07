import os

if "OMP_NUM_THREADS" in os.environ:
    try:
        int(os.environ["OMP_NUM_THREADS"])
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


def parse_args():
    parser = argparse.ArgumentParser(description="Train GNN edge classifier for grouping candidate BGC sub-genes")
    parser.add_argument("--graph_path", type=str, default="dataset/gnn/graphs.pt", help="Path to saved graphs.pt")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--hidden_channels", type=int, default=64, help="Hidden channels for GAT")
    parser.add_argument("--heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay (L2 regularization)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (number of contig graphs)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/gnn", help="Directory to save the trained GNN model")
    return parser.parse_args()


class GATBGC(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, heads=4, dropout=0.3, edge_attr_channels=2):
        super(GATBGC, self).__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
        node_channels = hidden_channels * heads
        self.edge_classifier = torch.nn.Sequential(
            torch.nn.Linear(node_channels * 2 + edge_attr_channels, hidden_channels),
            torch.nn.ELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_channels, 2),
        )

    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, x, edge_index, edge_attr=None):
        node_emb = self.encode(x, edge_index)
        src, dst = edge_index
        if edge_attr is None:
            edge_attr = node_emb.new_zeros((edge_index.size(1), 0))
        edge_input = torch.cat([node_emb[src], node_emb[dst], edge_attr], dim=-1)
        return self.edge_classifier(edge_input)


def train(model, loader, optimizer, device, class_weights):
    model.train()
    total_loss = 0.0
    total_edges = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr)
        loss = F.cross_entropy(out, data.edge_label, weight=class_weights)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.edge_label.numel()
        total_edges += data.edge_label.numel()

    return total_loss / max(total_edges, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.edge_attr)
        preds = out.argmax(dim=-1)
        all_preds.append(preds.cpu())
        all_labels.append(data.edge_label.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, precision, recall, f1


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    print(f"Loading graphs from {args.graph_path}...")
    graphs = torch.load(args.graph_path, weights_only=False)
    graphs = [g for g in graphs if hasattr(g, "edge_label") and g.edge_label.numel() > 0]
    if not graphs:
        raise ValueError("No graphs with edge labels were found. Rebuild graphs with src/gnn_dataset.py.")

    if all(hasattr(g, "split") for g in graphs):
        train_graphs = [g for g in graphs if g.split == "train"]
        val_graphs = [g for g in graphs if g.split == "val"]
        if not train_graphs or not val_graphs:
            train_graphs, val_graphs = train_test_split(graphs, test_size=0.2, random_state=42)
    else:
        train_graphs, val_graphs = train_test_split(graphs, test_size=0.2, random_state=42)
    print(f"Train graphs (contigs): {len(train_graphs)}, Validation graphs: {len(val_graphs)}")

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)

    all_y = torch.cat([g.edge_label for g in train_graphs]).numpy()
    class_counts = np.bincount(all_y, minlength=2)
    total_samples = len(all_y)
    weights = total_samples / (2.0 * np.maximum(class_counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    print(f"Computed Edge Class Weights: {weights}")

    in_channels = graphs[0].x.size(1)
    edge_attr_channels = graphs[0].edge_attr.size(1) if hasattr(graphs[0], "edge_attr") else 0
    model = GATBGC(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        heads=args.heads,
        dropout=args.dropout,
        edge_attr_channels=edge_attr_channels,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        loss = train(model, train_loader, optimizer, device, class_weights)
        acc, p, r, f1 = evaluate(model, val_loader, device)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val Acc: {acc:.4f} | Val F1: {f1:.4f} | Val P: {p:.4f} | Val R: {r:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            model_save_path = os.path.join(args.output_dir, "best_gat_edge_model.pth")
            torch.save(model.state_dict(), model_save_path)

    print(f"Training Complete! Best Val F1: {best_f1:.4f}")
    print(f"Best model saved to {os.path.join(args.output_dir, 'best_gat_edge_model.pth')}")


if __name__ == "__main__":
    main()
