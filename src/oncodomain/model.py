import torch
import torch.nn as nn


class GeneExpressionEmbedding(nn.Module):
    """
    Sections 1–3 of the OncoDomain architecture.

    Section 1
        Gene token embedding

    Section 2
        Expression value embedding

    Section 3
        Combine both embeddings

    Input
    -----
    gene_tokens:
        [batch_size, n_genes]

    expression_values:
        [batch_size, n_genes]

    Output
    ------
    embeddings:
        [batch_size, n_genes, embedding_dimension]
    """

    def __init__(self, config):
        super().__init__()

        self.embedding_dim = config["embedding_dimension"]
        self.vocab_size = config["n_genes"]

        self.gene_embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
        )

        self.expression_embedding = nn.Linear(
            in_features=1,
            out_features=self.embedding_dim,
        )

    def forward(
        self,
        gene_tokens,
        expression_values,
    ):
        
        gene_embed = self.gene_embedding(
            gene_tokens
        )

        expression_embed = self.expression_embedding(
            expression_values.unsqueeze(-1)
        )

        embeddings = gene_embed + expression_embed
        return embeddings
    
class TransformerBackbone(nn.Module):
    """
    Section 4

    Transformer encoder that contextualizes the
    gene-expression embeddings.

    Input
    -----
    x:
        [batch_size, n_genes, embedding_dimension]

    Output
    ------
    x:
        [batch_size, n_genes, embedding_dimension]
    """

    def __init__(self, config):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["embedding_dimension"],
            nhead=config["num_attention_heads"],
            dim_feedforward=config["hidden_dimension"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config["transformer_depth"],
        )

    def forward(self, x):
        return self.encoder(x)