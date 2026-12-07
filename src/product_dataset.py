import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple


class ProductDataset(Dataset):
    def __init__(
        self,
        metadata_path: str,
        proteins_path: str,
        split: str,
        label2id: Optional[Dict[str, int]] = None,
        max_protein_length: int = 1024,
        max_proteins: int = 64,
        require_label: bool = True,
        protein_select_strategy: str = "priority_head_tail",
    ):
        self.metadata = pd.read_csv(metadata_path)
        self.proteins = pd.read_csv(proteins_path)
        self.max_protein_length = max_protein_length
        self.max_proteins = max_proteins
        self.require_label = require_label
        self.protein_select_strategy = protein_select_strategy

        if split != "all":
            self.metadata = self.metadata[self.metadata["split"] == split].copy()
        self.metadata = self.metadata.reset_index(drop=True)

        if label2id is None:
            labels = sorted(self.metadata["product_label_level1"].dropna().unique().tolist())
            self.label2id = {label: idx for idx, label in enumerate(labels)}
        else:
            self.label2id = dict(label2id)
        self.id2label = {idx: label for label, idx in self.label2id.items()}

        self.protein_groups = {
            sample_id: group.sort_values("gene_order").reset_index(drop=True)
            for sample_id, group in self.proteins.groupby("sample_id")
        }

        self.samples = []
        for _, row in self.metadata.iterrows():
            sample_id = row["sample_id"]
            if sample_id not in self.protein_groups:
                continue

            label = row.get("product_label_level1", None)
            if self.require_label:
                if pd.isna(label) or label not in self.label2id:
                    continue
                label_id = self.label2id[label]
            else:
                label_id = self.label2id[label] if (pd.notna(label) and label in self.label2id) else -1

            sample = row.to_dict()
            sample["label_id"] = label_id
            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def _priority_rank(self, row: pd.Series) -> int:
        gene_type = str(row.get("gene_type", "unknown")).lower()
        if gene_type in {"biosynthetic", "core"}:
            return 0
        if gene_type == "tailoring":
            return 1
        if gene_type in {"regulator", "transporter"}:
            return 2
        return 3

    def _select_head_tail(self, group: pd.DataFrame) -> pd.DataFrame:
        head_count = self.max_proteins // 2
        tail_count = self.max_proteins - head_count
        selected_indices = list(group.head(head_count).index)
        selected_indices.extend(idx for idx in group.tail(tail_count).index if idx not in selected_indices)
        return group.loc[selected_indices].sort_values("gene_order").reset_index(drop=True)

    def _select_priority_head_tail(self, group: pd.DataFrame) -> pd.DataFrame:
        ranked = group.copy()
        ranked["_priority"] = ranked.apply(self._priority_rank, axis=1)
        ranked["_seq_len"] = ranked["sequence"].fillna("").astype(str).str.len()

        top_priority = ranked.sort_values(
            by=["_priority", "_seq_len", "gene_order"],
            ascending=[True, False, True],
        ).head(self.max_proteins)

        if len(top_priority) >= self.max_proteins:
            return top_priority.sort_values("gene_order").drop(columns=["_priority", "_seq_len"]).reset_index(drop=True)

        selected_indices = list(top_priority.index)
        remaining = ranked.loc[~ranked.index.isin(selected_indices)].sort_values("gene_order")
        needed = self.max_proteins - len(selected_indices)
        if needed > 0 and not remaining.empty:
            head_count = needed // 2
            tail_count = needed - head_count
            extra_indices = list(remaining.head(head_count).index)
            extra_indices.extend(idx for idx in remaining.tail(tail_count).index if idx not in extra_indices)
            selected_indices.extend(extra_indices)

        return ranked.loc[selected_indices].sort_values("gene_order").drop(columns=["_priority", "_seq_len"]).reset_index(drop=True)

    def _select_proteins(self, group: pd.DataFrame) -> pd.DataFrame:
        if len(group) <= self.max_proteins:
            return group.reset_index(drop=True)

        if self.protein_select_strategy == "head":
            return group.iloc[: self.max_proteins].copy().reset_index(drop=True)
        if self.protein_select_strategy == "head_tail":
            return self._select_head_tail(group)
        if self.protein_select_strategy == "priority_head_tail":
            return self._select_priority_head_tail(group)

        raise ValueError(f"Unsupported protein_select_strategy: {self.protein_select_strategy}")

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.samples[idx]
        sample_id = row["sample_id"]
        proteins = self._select_proteins(self.protein_groups[sample_id])

        sequences = proteins["sequence"].fillna("").astype(str).tolist()
        sequences = [seq[: self.max_protein_length - 2] for seq in sequences]
        protein_ids = proteins["protein_id"].astype(str).tolist()

        return {
            "sample_id": sample_id,
            "label": row["label_id"],
            "sequences": sequences,
            "protein_ids": protein_ids,
            "protein_count": len(sequences),
        }


class ProductCollator:
    def __init__(self, tokenizer, max_protein_length: int = 1024, max_proteins: int = 64):
        self.tokenizer = tokenizer
        self.max_protein_length = max_protein_length
        self.max_proteins = max_proteins

    def __call__(self, batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_num_proteins = min(max(item["protein_count"] for item in batch), self.max_proteins)

        flat_sequences: List[str] = []
        protein_mask = torch.zeros((batch_size, max_num_proteins), dtype=torch.long)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        sample_ids = [item["sample_id"] for item in batch]

        for i, item in enumerate(batch):
            seqs = item["sequences"][:max_num_proteins]
            flat_sequences.extend(seqs)
            protein_mask[i, : len(seqs)] = 1

        encoded = self.tokenizer(
            flat_sequences,
            padding=True,
            truncation=True,
            max_length=self.max_protein_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "protein_mask": protein_mask,
            "labels": labels,
            "sample_ids": sample_ids,
        }


def build_label_mappings(metadata_path: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    metadata = pd.read_csv(metadata_path)
    labels = sorted(metadata["product_label_level1"].dropna().unique().tolist())
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label
