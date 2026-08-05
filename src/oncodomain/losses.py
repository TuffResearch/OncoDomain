import torch
import torch.nn as nn


class MaskedReconstructionLoss(nn.Module):
    def __init__(self, loss_type="smooth_l1"):
        super().__init__()

        if loss_type == "smooth_l1":
            self.loss_function = nn.SmoothL1Loss(
                reduction="mean"
            )
        elif loss_type == "mse":
            self.loss_function = nn.MSELoss(
                reduction="mean"
            )
        else:
            raise ValueError(
                "reconstruction_loss must be "
                "'smooth_l1' or 'mse'."
            )

    def forward(
        self,
        reconstructed_expression,
        target_expression,
        mask,
    ):
        if (
            reconstructed_expression.shape
            != target_expression.shape
        ):
            raise ValueError(
                "Reconstructed and target expression "
                "tensors must have identical shapes."
            )

        if mask.shape != target_expression.shape:
            raise ValueError(
                "Mask and target expression tensors "
                "must have identical shapes."
            )

        mask = mask.bool()

        if not mask.any().item():
            return (
                reconstructed_expression.sum()
                * 0.0
            )

        return self.loss_function(
            reconstructed_expression[mask],
            target_expression[mask],
        )


class MaskedDomainLoss(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.reconstruction_loss = (
            MaskedReconstructionLoss(
                loss_type=config.get(
                    "reconstruction_loss",
                    "smooth_l1",
                )
            )
        )

        self.domain_loss = nn.CrossEntropyLoss()

        weights = config["loss_weights"]

        self.reconstruction_weight = float(
            weights["reconstruction"]
        )

        self.domain_weight = float(
            weights["domain"]
        )

    def forward(self, outputs, batch):
        reconstruction = self.reconstruction_loss(
            outputs["reconstructed_expression"],
            batch["expression_values"],
            batch["mask"],
        )

        domain = self.domain_loss(
            outputs["domain_logits"],
            batch["domain_label"].long(),
        )

        total = (
            self.reconstruction_weight
            * reconstruction
            + self.domain_weight
            * domain
        )

        return {
            "total_loss": total,
            "reconstruction_loss": reconstruction,
            "domain_loss": domain,
        }