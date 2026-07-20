import torch

from src.oncodomain.model import (
    GeneExpressionEmbedding,
    TransformerBackbone,
)


def make_test_config():
    """
    Small configuration for a fast model test.

    This tests the model logic without loading all 18,253 genes.
    """
    return {
        "n_genes": 128,
        "embedding_dimension": 32,
        "num_attention_heads": 4,
        "num_latent_tokens": 16,
        "feedforward_dimension": 128,
        "transformer_depth": 2,
        "dropout": 0.1,
    }


def test_embedding_output_shape():
    config = make_test_config()

    batch_size = 2
    n_genes = config["n_genes"]
    embedding_dimension = config["embedding_dimension"]

    gene_tokens = torch.arange(n_genes)
    gene_tokens = gene_tokens.unsqueeze(0).expand(
        batch_size,
        -1,
    )

    expression_values = torch.randn(
        batch_size,
        n_genes,
    )

    embedding = GeneExpressionEmbedding(config)

    output = embedding(
        gene_tokens,
        expression_values,
    )

    expected_shape = (
        batch_size,
        n_genes,
        embedding_dimension,
    )

    assert output.shape == expected_shape
    assert torch.isfinite(output).all()


def test_backbone_output_shape():
    config = make_test_config()

    batch_size = 2
    n_genes = config["n_genes"]
    embedding_dimension = config["embedding_dimension"]
    num_latent_tokens = config["num_latent_tokens"]

    gene_tokens = torch.arange(n_genes)
    gene_tokens = gene_tokens.unsqueeze(0).expand(
        batch_size,
        -1,
    )

    expression_values = torch.randn(
        batch_size,
        n_genes,
    )

    embedding = GeneExpressionEmbedding(config)
    backbone = TransformerBackbone(config)

    gene_embeddings = embedding(
        gene_tokens,
        expression_values,
    )

    latent_embeddings = backbone(
        gene_embeddings
    )

    expected_shape = (
        batch_size,
        num_latent_tokens,
        embedding_dimension,
    )

    assert latent_embeddings.shape == expected_shape
    assert torch.isfinite(latent_embeddings).all()


def test_backward_pass():
    config = make_test_config()

    batch_size = 2
    n_genes = config["n_genes"]

    gene_tokens = torch.arange(n_genes)
    gene_tokens = gene_tokens.unsqueeze(0).expand(
        batch_size,
        -1,
    )

    expression_values = torch.randn(
        batch_size,
        n_genes,
        requires_grad=True,
    )

    embedding = GeneExpressionEmbedding(config)
    backbone = TransformerBackbone(config)

    gene_embeddings = embedding(
        gene_tokens,
        expression_values,
    )

    latent_embeddings = backbone(
        gene_embeddings
    )

    loss = latent_embeddings.mean()
    loss.backward()

    assert expression_values.grad is not None
    assert torch.isfinite(expression_values.grad).all()

    embedding_gradients = [
        parameter.grad
        for parameter in embedding.parameters()
        if parameter.requires_grad
    ]

    backbone_gradients = [
        parameter.grad
        for parameter in backbone.parameters()
        if parameter.requires_grad
    ]

    assert any(
        gradient is not None
        for gradient in embedding_gradients
    )

    assert any(
        gradient is not None
        for gradient in backbone_gradients
    )


def test_pooled_sample_embedding():
    config = make_test_config()

    batch_size = 2
    n_genes = config["n_genes"]
    embedding_dimension = config["embedding_dimension"]

    gene_tokens = torch.arange(n_genes)
    gene_tokens = gene_tokens.unsqueeze(0).expand(
        batch_size,
        -1,
    )

    expression_values = torch.randn(
        batch_size,
        n_genes,
    )

    embedding = GeneExpressionEmbedding(config)
    backbone = TransformerBackbone(config)

    latent_embeddings = backbone(
        embedding(
            gene_tokens,
            expression_values,
        )
    )

    sample_embedding = latent_embeddings.mean(dim=1)

    assert sample_embedding.shape == (
        batch_size,
        embedding_dimension,
    )
