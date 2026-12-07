import torch
from torch import nn
from transformers import AutoModel


class ProductClassifier(nn.Module):
    def __init__(
        self,
        esm_model_name: str,
        num_labels: int,
        hidden_dim: int = 256,
        num_attention_heads: int = 4,
        num_transformer_layers: int = 2,
        dropout: float = 0.1,
        local_files_only: bool = False,
    ):
        super().__init__()
        self.esm = AutoModel.from_pretrained(esm_model_name, local_files_only=local_files_only)
        esm_hidden_size = self.esm.config.hidden_size

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=esm_hidden_size,
            nhead=num_attention_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.cluster_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(esm_hidden_size, num_labels)

    def _mean_pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        masked = last_hidden_state * mask
        summed = masked.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        return summed / lengths

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        protein_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ):
        protein_outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        protein_embeddings = self._mean_pool(protein_outputs.last_hidden_state, attention_mask)

        batch_size, max_proteins = protein_mask.shape
        hidden_size = protein_embeddings.shape[-1]
        protein_embeddings = protein_embeddings.view(batch_size, max_proteins, hidden_size)

        cluster_outputs = self.cluster_encoder(
            protein_embeddings,
            src_key_padding_mask=protein_mask == 0,
        )

        mask = protein_mask.unsqueeze(-1).float()
        pooled = (cluster_outputs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.classifier(self.dropout(pooled))

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return {"loss": loss, "logits": logits}
