import torch
import torch.nn as nn


class GeneExpressionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embedding_dimension = config[
            "embedding_dimension"
        ]

        self.n_genes = config["n_genes"]

        self.gene_embedding = nn.Embedding(
            num_embeddings=self.n_genes,
            embedding_dim=self.embedding_dimension,
        )

        self.expression_embedding = nn.Linear(
            in_features=1,
            out_features=self.embedding_dimension,
        )

        self.mask_embedding = nn.Parameter(
            torch.empty(
                1,
                1,
                self.embedding_dimension,
            )
        )

        nn.init.normal_(
            self.mask_embedding,
            mean=0.0,
            std=0.02,
        )

        self.layer_norm = nn.LayerNorm(
            self.embedding_dimension
        )

        self.dropout = nn.Dropout(
            config["dropout"]
        )

    def forward(
        self,
        gene_tokens,
        expression_values,
        mask=None,
    ):
        gene_embeddings = self.gene_embedding(
            gene_tokens
        )

        expression_embeddings = (
            self.expression_embedding(
                expression_values.unsqueeze(-1)
            )
        )

        embeddings = (
            gene_embeddings
            + expression_embeddings
        )

        if mask is not None:
            if mask.shape != expression_values.shape:
                raise ValueError(
                    "Mask and expression values must "
                    "have identical shapes."
                )

            mask_values = mask.unsqueeze(-1).to(
                dtype=embeddings.dtype
            )

            embeddings = (
                embeddings
                + mask_values
                * self.mask_embedding
            )

        embeddings = self.layer_norm(
            embeddings
        )

        return self.dropout(embeddings)


class TransformerBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()

        embedding_dimension = config[
            "embedding_dimension"
        ]

        num_attention_heads = config[
            "num_attention_heads"
        ]

        num_latent_tokens = config[
            "num_latent_tokens"
        ]

        feedforward_dimension = config[
            "feedforward_dimension"
        ]

        dropout = config["dropout"]

        self.latent_tokens = nn.Parameter(
            torch.empty(
                1,
                num_latent_tokens,
                embedding_dimension,
            )
        )

        nn.init.normal_(
            self.latent_tokens,
            mean=0.0,
            std=0.02,
        )

        self.latent_layer_norm = nn.LayerNorm(
            embedding_dimension
        )

        self.gene_layer_norm = nn.LayerNorm(
            embedding_dimension
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dimension,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_attention_dropout = nn.Dropout(
            dropout
        )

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
            norm=nn.LayerNorm(
                embedding_dimension
            ),
        )

    def forward(self, gene_embeddings):
        batch_size = gene_embeddings.shape[0]

        latent_tokens = self.latent_tokens.expand(
            batch_size,
            -1,
            -1,
        )

        normalized_latents = self.latent_layer_norm(
            latent_tokens
        )

        normalized_genes = self.gene_layer_norm(
            gene_embeddings
        )

        cross_attention_output, _ = (
            self.cross_attention(
                query=normalized_latents,
                key=normalized_genes,
                value=normalized_genes,
                need_weights=False,
            )
        )

        latent_tokens = (
            latent_tokens
            + self.cross_attention_dropout(
                cross_attention_output
            )
        )

        latent_embeddings = (
            self.transformer_encoder(
                latent_tokens
            )
        )

        return latent_embeddings


class MeanPooling(nn.Module):
    def forward(self, latent_tokens):
        return latent_tokens.mean(dim=1)


class GradientReversalFunction(
    torch.autograd.Function
):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        reversed_gradient = (
            -ctx.lambda_ * grad_output
        )

        return reversed_gradient, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()

        self.lambda_ = float(lambda_)

    def forward(self, x):
        return GradientReversalFunction.apply(
            x,
            self.lambda_,
        )

    def set_lambda(self, lambda_):
        self.lambda_ = float(lambda_)


class MaskedExpressionDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        embedding_dimension = config[
            "embedding_dimension"
        ]

        hidden_dimension = config.get(
            "reconstruction_hidden_dimension",
            config["feedforward_dimension"],
        )

        n_genes = config["n_genes"]
        dropout = config["dropout"]

        self.decoder = nn.Sequential(
            nn.Linear(
                embedding_dimension,
                hidden_dimension,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dimension,
                n_genes,
            ),
        )

    def forward(self, latent_embedding):
        return self.decoder(
            latent_embedding
        )


class DomainClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        embedding_dimension = config[
            "embedding_dimension"
        ]

        hidden_dimension = config.get(
            "domain_hidden_dimension",
            embedding_dimension,
        )

        n_domains = config.get(
            "n_domains",
            2,
        )

        dropout = config["dropout"]

        self.classifier = nn.Sequential(
            nn.Linear(
                embedding_dimension,
                hidden_dimension,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dimension,
                n_domains,
            ),
        )

    def forward(self, latent_embedding):
        return self.classifier(
            latent_embedding
        )


class OncoDomainModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        grl_lambda = config.get(
            "grl_lambda",
            config.get("grl_max_lambda", 1.0),
        )

        self.embedding = GeneExpressionEmbedding(
            config
        )

        self.backbone = TransformerBackbone(
            config
        )

        self.pool = MeanPooling()

        self.reconstruction_decoder = (
            MaskedExpressionDecoder(config)
        )

        self.grl = GradientReversalLayer(
            lambda_=grl_lambda
        )

        self.domain_head = DomainClassifier(
            config
        )

    def encode(
        self,
        gene_tokens,
        expression_values,
        mask=None,
    ):
        gene_embeddings = self.embedding(
            gene_tokens,
            expression_values,
            mask=mask,
        )

        latent_tokens = self.backbone(
            gene_embeddings
        )

        return self.pool(latent_tokens)

    def forward(
        self,
        gene_tokens,
        masked_expression_values,
        mask,
    ):
        latent_embedding = self.encode(
            gene_tokens,
            masked_expression_values,
            mask=mask,
        )

        reconstructed_expression = (
            self.reconstruction_decoder(
                latent_embedding
            )
        )

        domain_logits = self.domain_head(
            self.grl(latent_embedding)
        )

        return {
            "reconstructed_expression":
                reconstructed_expression,
            "domain_logits": domain_logits,
            "latent_embedding":
                latent_embedding,
        }

    def set_grl_lambda(self, lambda_):
        self.grl.set_lambda(lambda_)