import torch

from src.oncodomain.utils import load_config
from src.oncodomain.data import make_loaders
from src.oncodomain.model import (
    GeneExpressionEmbedding,
    TransformerBackbone,
)


def test_embedding_and_transformer():

    config = load_config("configs/config.yaml")

    loaders = make_loaders(config)

    batch = next(iter(loaders["mmd_train"]))

    embedding = GeneExpressionEmbedding(config)

    transformer = TransformerBackbone(config)

    x = embedding(
        batch["gene_tokens"],
        batch["expression_values"],
    )

    print("\n===== EMBEDDING =====")
    print("Output:", x.shape)

    x = transformer(x)

    print("\n===== TRANSFORMER =====")
    print("Output:", x.shape)

    expected = (
        config["batch_size"],
        config["n_genes"],
        config["embedding_dimension"],
    )

    assert x.shape == expected
    assert torch.isfinite(x).all()

    print("\n✅ TransformerBackbone passed.")


if __name__ == "__main__":
    test_embedding_and_transformer()