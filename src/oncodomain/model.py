import torch
import torch.nn as nn




class GeneExpressionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding_dimension = config["embedding_dimension"]
        self.n_genes = config["n_genes"]

        self.gene_embedding = nn.Embedding(
            num_embeddings=self.n_genes,
            embedding_dim=self.embedding_dimension,
        )
        self.expression_embedding = nn.Linear(
            in_features=1,
            out_features=self.embedding_dimension,
        )
        self.layer_norm = nn.LayerNorm(self.embedding_dimension)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, gene_tokens, expression_values):
        gene_embeddings = self.gene_embedding(gene_tokens)
        expression_embeddings = self.expression_embedding(
            expression_values.unsqueeze(-1)
        )
        embeddings = gene_embeddings + expression_embeddings
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings




class TransformerBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()

        embedding_dimension   = config["embedding_dimension"]
        num_attention_heads   = config["num_attention_heads"]
        num_latent_tokens     = config["num_latent_tokens"]
        feedforward_dimension = config["feedforward_dimension"]
        dropout               = config["dropout"]

        self.latent_tokens = nn.Parameter(
            torch.empty(1, num_latent_tokens, embedding_dimension)
        )
        nn.init.normal_(self.latent_tokens, mean=0.0, std=0.02)

        self.latent_layer_norm = nn.LayerNorm(embedding_dimension)
        self.gene_layer_norm = nn.LayerNorm(embedding_dimension)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dimension,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attention_dropout = nn.Dropout(dropout)

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dimension,
            nhead=num_attention_heads,
            dim_feedforward=feedforward_dimension,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=transformer_layer,
            num_layers=config["transformer_depth"],
            norm=nn.LayerNorm(embedding_dimension),
        )

    def forward(self, x):
        batch_size = x.shape[0]

        latent_tokens = self.latent_tokens.expand(batch_size, -1, -1)

        normalized_latents = self.latent_layer_norm(latent_tokens)
        normalized_genes = self.gene_layer_norm(x)

        cross_attention_output, _ = self.cross_attention(
            query=normalized_latents,
            key=normalized_genes,
            value=normalized_genes,
            need_weights=False,
        )

        latent_tokens = latent_tokens + self.cross_attention_dropout(
            cross_attention_output
        )

        latent_embeddings = self.transformer_encoder(latent_tokens)
        return latent_embeddings




class MeanPooling(nn.Module):
    def forward(self, x):
        return x.mean(dim=1)



class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)




def make_head(in_dim, hidden_dim, out_dim, dropout):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class OncoDomainModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        dim      = config["embedding_dimension"]
        dropout  = config["dropout"]
        n_cancer = config["n_cancer_types"]
        n_tumor  = 2
        n_domain = 2

        self.embedding = GeneExpressionEmbedding(config)
        self.backbone = TransformerBackbone(config)
        self.pool = MeanPooling()

        self.grl = GradientReversalLayer(lambda_=1.0)

        self.tumor_head    = make_head(dim, dim, n_tumor,  dropout)
        self.cancer_head   = make_head(dim, dim, n_cancer, dropout)
        self.domain_head   = make_head(dim, dim, n_domain, dropout)
        self.survival_head = make_head(dim, dim, 1,        dropout)

    def forward(self, gene_tokens, expression_values):
        x = self.embedding(gene_tokens, expression_values)
        latents = self.backbone(x)
        z = self.pool(latents)

        tumor_logits  = self.tumor_head(z)
        cancer_logits = self.cancer_head(z)
        risk_score    = self.survival_head(z).squeeze(-1)

        z_rev = self.grl(z)
        domain_logits = self.domain_head(z_rev)

        return {
            "tumor_logits":     tumor_logits,
            "cancer_logits":    cancer_logits,
            "domain_logits":    domain_logits,
            "risk_score":       risk_score,
            "latent_embedding": z,
        }
