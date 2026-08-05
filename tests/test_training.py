import torch
import sys

from torch.utils.data import DataLoader

from src.oncodomain.model import OncoDomainModel
from src.oncodomain.training import Trainer
from src.oncodomain.losses import MultiTaskLoss


config = {

    "device": "mps",

    "embedding_dimension": 256,
    "n_genes": 18253,

    "dropout": 0.15,

    "num_attention_heads": 8,
    "num_latent_tokens": 128,
    "feedforward_dimension": 1024,
    "transformer_depth": 4,

    "n_cancer_types": 8,

    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "num_epochs": 100,

    "grad_clip": 1.0,

    "loss_weights": {
        "tumor_classification": 1.0,
        "cancer_classification": 1.0,
        "domain_adaptation": 1.0,
        "survival_prediction": 1.0,
    },
}


print("\n===== TRAINING STAGE 2 TEST =====")


model = OncoDomainModel(config)

loss_fn = MultiTaskLoss(config)


trainer = Trainer(
    model,
    loss_fn,
    config,
)


B = 2


dataset = [

    {
        "gene_tokens": torch.arange(
            config["n_genes"]
        ),

        "expression_values": torch.randn(
            config["n_genes"]
        ),

        "tumor_label": torch.tensor(
            1
        ),

        "cancer_label": torch.tensor(
            2
        ),

        "domain_label": torch.tensor(
            0
        ),

        "survival_time": torch.tensor(
            500.0
        ),

        "survival_event": torch.tensor(
            1.0
        ),

        "survival_mask": torch.tensor(
            True
        ),
    }

    for _ in range(4)

]


loader = DataLoader(
    dataset,
    batch_size=B,
)



before = (
    model.embedding.gene_embedding.weight
    .detach()
    .clone()
)


train_loss = trainer.train_epoch(
    loader
)


after = (
    model.embedding.gene_embedding.weight
    .detach()
)



changed = not torch.equal(
    before,
    after,
)


print(
    "Training loss:",
    train_loss
)


print(
    "Parameters updated:",
    changed
)


if not changed:
    print(
        "\nTraining failed: parameters did not update"
    )
    sys.exit(1)



val_loss = trainer.validate_epoch(
    loader
)


print(
    "Validation loss:",
    val_loss
)



if len(trainer.history["train_loss"]) != 1:
    print(
        "\nTraining history failed"
    )
    sys.exit(1)


if len(trainer.history["val_loss"]) != 1:
    print(
        "\nValidation history failed"
    )
    sys.exit(1)



print(
    "\nStage 2 training loop passed"
)