import torch
import torch.nn as nn
from transformers import AutoModel

from .config import Config


class SentimentClassifier(nn.Module):
    """Transformer-based classifier for binary sentiment analysis."""

    def __init__(self, cfg: Config):
        super().__init__()
        # Load the pretrained Transformer backbone
        self.backbone = AutoModel.from_pretrained(cfg.model_name)

        # Hidden size taken from the backbone configuration
        hidden_size = self.backbone.config.hidden_size

        # Dropout + linear layer for classification head
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(hidden_size, cfg.num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len]
        Returns logits of shape [batch_size, num_labels].
        """
        # Get outputs from the Transformer backbone
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        # CLS token representation (first token)
        cls_repr = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]

        # Apply dropout + classifier
        logits = self.classifier(self.dropout(cls_repr))  # [batch_size, num_labels]
        return logits


class DemoGPT(nn.Module):
    """
    A simple demo model used to check understanding of __init__ and forward
    in a PyTorch nn.Module. It takes token IDs as input and returns logits
    for a 2-class classification task.
    """

    def __init__(self, vocab_size: int = 2000, hidden_size: int = 32, num_classes: int = 2):
        super().__init__()
        # Simple embedding layer to map token IDs to vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
        )
        # Linear layer to map pooled representation to class logits
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: [batch_size, seq_len]
        Returns logits of shape [batch_size, num_classes].
        """
        # Embed token IDs -> [batch_size, seq_len, hidden_size]
        embedded = self.embedding(input_ids)

        # Mean-pool over sequence dimension -> [batch_size, hidden_size]
        pooled = embedded.mean(dim=1)

        # Final classification layer -> [batch_size, num_classes]
        logits = self.classifier(pooled)
        return logits
