import math
import os
from collections.abc import Mapping

import torch

from src.oncodomain.metrics import (
    domain_metrics,
    masked_reconstruction_metrics,
)
from src.oncodomain.utils import (
    create_folders,
    get_device,
    get_logger,
    save_json,
)


class Trainer:
    def __init__(
        self,
        model,
        loss_fn,
        config,
        logger=None,
    ):
        self.config = config
        self.device = get_device(
            config.get("device", "auto")
        )

        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config["num_epochs"],
        )

        self.num_epochs = config["num_epochs"]
        self.grad_clip = config.get("grad_clip", 1.0)
        self.logging_frequency = config.get(
            "logging_frequency",
            10,
        )

        self.mask_ratio = config.get(
            "mask_ratio",
            0.30,
        )

        self.mask_token_value = config.get(
            "mask_token_value",
            0.0,
        )

        if not 0.0 < self.mask_ratio <= 1.0:
            raise ValueError(
                "mask_ratio must be greater than 0 "
                "and less than or equal to 1."
            )

        self.use_grl = config.get(
            "use_grl",
            True,
        )

        self.grl_gamma = config.get(
            "grl_gamma",
            10.0,
        )

        self.grl_max_lambda = config.get(
            "grl_max_lambda",
            1.0,
        )

        self.early_stopping_enabled = config.get(
            "early_stopping",
            True,
        )

        self.patience = config.get(
            "patience",
            10,
        )

        self.balance_domains = config.get(
            "balance_domains",
            True,
        )

        self.use_amp = (
            config.get("mixed_precision", False)
            and self.device.type == "cuda"
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        create_folders(config)

        self.best_checkpoint_path = config[
            "checkpoint_paths"
        ]["best_model"]

        self.last_checkpoint_path = config[
            "checkpoint_paths"
        ]["last_model"]

        self.history_path = config[
            "results_paths"
        ].get(
            "training_history",
            os.path.join(
                config["results_paths"]["results_dir"],
                "training_history.json",
            ),
        )

        self.logger = logger or get_logger(
            name="oncodomain.training",
            log_file=config.get("log_file"),
        )

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

        self.history = {
            "train_total_loss": [],
            "train_reconstruction_loss": [],
            "train_domain_loss": [],
            "train_masked_mae": [],
            "train_masked_rmse": [],
            "train_domain_accuracy": [],
            "train_domain_balanced_accuracy": [],
            "val_total_loss": [],
            "val_reconstruction_loss": [],
            "val_domain_loss": [],
            "val_masked_mae": [],
            "val_masked_rmse": [],
            "val_domain_accuracy": [],
            "val_domain_balanced_accuracy": [],
            "learning_rate": [],
            "grl_lambda": [],
        }

    def move_batch(self, batch):
        return {
            key: (
                value.to(self.device)
                if torch.is_tensor(value)
                else value
            )
            for key, value in batch.items()
        }

    def _required_batch(self, batch):
        required = {
            "gene_tokens",
            "expression_values",
            "domain_label",
        }

        missing = required.difference(batch)

        if missing:
            raise KeyError(
                "Batch is missing required fields: "
                + ", ".join(sorted(missing))
            )

        return {
            "gene_tokens": batch["gene_tokens"],
            "expression_values": batch[
                "expression_values"
            ],
            "domain_label": batch["domain_label"],
        }

    def _create_mask(
        self,
        expression_values,
        generator=None,
    ):
        shape = expression_values.shape

        if generator is None:
            random_values = torch.rand(
                shape,
                device=expression_values.device,
            )
        else:
            random_values = torch.rand(
                shape,
                generator=generator,
                device="cpu",
            ).to(expression_values.device)

        mask = random_values < self.mask_ratio

        rows_without_mask = ~mask.any(dim=1)

        if rows_without_mask.any():
            missing_rows = (
                rows_without_mask
                .nonzero(as_tuple=False)
                .flatten()
            )

            if generator is None:
                random_genes = torch.randint(
                    low=0,
                    high=expression_values.shape[1],
                    size=(missing_rows.numel(),),
                    device=expression_values.device,
                )
            else:
                random_genes = torch.randint(
                    low=0,
                    high=expression_values.shape[1],
                    size=(missing_rows.numel(),),
                    generator=generator,
                    device="cpu",
                ).to(expression_values.device)

            mask[missing_rows, random_genes] = True

        return mask

    def _mask_batch(
        self,
        batch,
        generator=None,
    ):
        expression_values = batch[
            "expression_values"
        ]

        mask = self._create_mask(
            expression_values,
            generator=generator,
        )

        masked_expression_values = (
            expression_values.clone()
        )

        masked_expression_values[mask] = (
            self.mask_token_value
        )

        batch["mask"] = mask
        batch["masked_expression_values"] = (
            masked_expression_values
        )

        return batch

    @staticmethod
    def _merge_batches(batches):
        required_keys = (
            "gene_tokens",
            "expression_values",
            "domain_label",
        )

        merged = {}

        for key in required_keys:
            merged[key] = torch.cat(
                [batch[key] for batch in batches],
                dim=0,
            )

        return merged

    @staticmethod
    def _loader_list(loaders):
        if isinstance(loaders, Mapping):
            return list(loaders.values())

        if isinstance(loaders, (list, tuple)):
            return list(loaders)

        return [loaders]

    def _iterate_batches(
        self,
        loaders,
        balance_domains,
    ):
        loader_list = self._loader_list(loaders)

        if not loader_list:
            raise ValueError(
                "At least one DataLoader is required."
            )

        if (
            len(loader_list) == 1
            or not balance_domains
        ):
            for loader in loader_list:
                for batch in loader:
                    yield self._required_batch(batch)

            return

        number_steps = max(
            len(loader)
            for loader in loader_list
        )

        iterators = [
            iter(loader)
            for loader in loader_list
        ]

        for _ in range(number_steps):
            batches = []

            for index, loader in enumerate(
                loader_list
            ):
                try:
                    batch = next(iterators[index])
                except StopIteration:
                    iterators[index] = iter(loader)
                    batch = next(iterators[index])

                batches.append(
                    self._required_batch(batch)
                )

            yield self._merge_batches(batches)

    def _set_grl_lambda(
        self,
        epoch_index,
        batch_index,
        number_batches,
    ):
        if not self.use_grl:
            lambda_value = 0.0
        else:
            total_steps = max(
                self.num_epochs * number_batches,
                1,
            )

            current_step = (
                epoch_index * number_batches
                + batch_index
            )

            progress = min(
                current_step / total_steps,
                1.0,
            )

            lambda_value = (
                self.grl_max_lambda
                * (
                    2.0
                    / (
                        1.0
                        + math.exp(
                            -self.grl_gamma
                            * progress
                        )
                    )
                    - 1.0
                )
            )

        self.model.set_grl_lambda(
            lambda_value
        )

        return lambda_value

    def _number_batches(
        self,
        loaders,
        balance_domains,
    ):
        loader_list = self._loader_list(loaders)

        if (
            len(loader_list) > 1
            and balance_domains
        ):
            return max(
                len(loader)
                for loader in loader_list
            )

        return sum(
            len(loader)
            for loader in loader_list
        )

    def _run_epoch(
        self,
        loaders,
        training,
        epoch_index,
    ):
        if training:
            self.model.train()
        else:
            self.model.eval()

        number_batches = self._number_batches(
            loaders,
            balance_domains=(
                self.balance_domains
                if training
                else False
            ),
        )

        if number_batches == 0:
            raise ValueError(
                "The supplied DataLoader contains no batches."
            )

        validation_generator = None

        if not training:
            validation_generator = torch.Generator(
                device="cpu"
            )

            validation_generator.manual_seed(
                self.config.get(
                    "random_seed",
                    42,
                )
            )

        total_samples = 0
        total_masked_values = 0

        loss_totals = {
            "total_loss": 0.0,
            "reconstruction_loss": 0.0,
            "domain_loss": 0.0,
        }

        reconstruction_metric_totals = {
            "masked_mae": 0.0,
            "masked_mse": 0.0,
        }

        domain_logits_all = []
        domain_labels_all = []

        last_grl_lambda = self.model.grl.lambda_

        batch_iterator = self._iterate_batches(
            loaders,
            balance_domains=(
                self.balance_domains
                if training
                else False
            ),
        )

        context = (
            torch.enable_grad()
            if training
            else torch.no_grad()
        )

        with context:
            for batch_index, batch in enumerate(
                batch_iterator
            ):
                batch = self.move_batch(batch)

                batch = self._mask_batch(
                    batch,
                    generator=validation_generator,
                )

                batch_size = batch[
                    "expression_values"
                ].shape[0]

                masked_count = int(
                    batch["mask"].sum().item()
                )

                if training:
                    last_grl_lambda = (
                        self._set_grl_lambda(
                            epoch_index,
                            batch_index,
                            number_batches,
                        )
                    )

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=self.use_amp,
                ):
                
                    outputs = self.model(
                        batch["gene_tokens"],
                        batch["masked_expression_values"],
                        batch["mask"],
                    )

                    loss_dict = self.loss_fn(
                        outputs,
                        batch,
                    )

                    loss = loss_dict[
                        "total_loss"
                    ]

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "A non-finite loss was encountered."
                    )

                if training:
                    self.scaler.scale(
                        loss
                    ).backward()

                    if self.grad_clip is not None:
                        self.scaler.unscale_(
                            self.optimizer
                        )

                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.grad_clip,
                        )

                    self.scaler.step(
                        self.optimizer
                    )

                    self.scaler.update()

                reconstruction_batch_metrics = (
                    masked_reconstruction_metrics(
                        outputs[
                            "reconstructed_expression"
                        ],
                        batch["expression_values"],
                        batch["mask"],
                    )
                )

                domain_batch_metrics = (
                    domain_metrics(
                        outputs["domain_logits"],
                        batch["domain_label"],
                    )
                )

                total_samples += batch_size
                total_masked_values += masked_count

                loss_totals["total_loss"] += (
                    loss_dict["total_loss"].item()
                    * batch_size
                )

                loss_totals[
                    "reconstruction_loss"
                ] += (
                    loss_dict[
                        "reconstruction_loss"
                    ].item()
                    * masked_count
                )

                loss_totals["domain_loss"] += (
                    loss_dict["domain_loss"].item()
                    * batch_size
                )

                reconstruction_metric_totals[
                    "masked_mae"
                ] += (
                    reconstruction_batch_metrics[
                        "masked_mae"
                    ]
                    * masked_count
                )

                reconstruction_metric_totals[
                    "masked_mse"
                ] += (
                    reconstruction_batch_metrics[
                        "masked_mse"
                    ]
                    * masked_count
                )

                domain_logits_all.append(
                    outputs["domain_logits"]
                    .detach()
                    .cpu()
                )

                domain_labels_all.append(
                    batch["domain_label"]
                    .detach()
                    .cpu()
                )

                if (
                    training
                    and self.logging_frequency > 0
                    and (
                        batch_index + 1
                    )
                    % self.logging_frequency
                    == 0
                ):
                    self.logger.info(
                        "Epoch %d batch %d/%d "
                        "loss=%.6f "
                        "reconstruction=%.6f "
                        "domain=%.6f "
                        "domain_accuracy=%.4f "
                        "grl_lambda=%.4f",
                        epoch_index + 1,
                        batch_index + 1,
                        number_batches,
                        loss_dict[
                            "total_loss"
                        ].item(),
                        loss_dict[
                            "reconstruction_loss"
                        ].item(),
                        loss_dict[
                            "domain_loss"
                        ].item(),
                        domain_batch_metrics[
                            "domain_accuracy"
                        ],
                        last_grl_lambda,
                    )

        domain_epoch_metrics = domain_metrics(
            torch.cat(
                domain_logits_all,
                dim=0,
            ),
            torch.cat(
                domain_labels_all,
                dim=0,
            ),
        )

        masked_denominator = max(
            total_masked_values,
            1,
        )

        sample_denominator = max(
            total_samples,
            1,
        )

        masked_mse = (
            reconstruction_metric_totals[
                "masked_mse"
            ]
            / masked_denominator
        )

        return {
            "total_loss": (
                loss_totals["total_loss"]
                / sample_denominator
            ),
            "reconstruction_loss": (
                loss_totals[
                    "reconstruction_loss"
                ]
                / masked_denominator
            ),
            "domain_loss": (
                loss_totals["domain_loss"]
                / sample_denominator
            ),
            "masked_mae": (
                reconstruction_metric_totals[
                    "masked_mae"
                ]
                / masked_denominator
            ),
            "masked_rmse": math.sqrt(
                max(masked_mse, 0.0)
            ),
            "domain_accuracy": (
                domain_epoch_metrics[
                    "domain_accuracy"
                ]
            ),
            "domain_balanced_accuracy": (
                domain_epoch_metrics[
                    "domain_balanced_accuracy"
                ]
            ),
            "grl_lambda": float(
                last_grl_lambda
            ),
        }

    def train_epoch(
        self,
        loaders,
        epoch_index=None,
    ):
        if epoch_index is None:
            epoch_index = self.current_epoch

        metrics = self._run_epoch(
            loaders=loaders,
            training=True,
            epoch_index=epoch_index,
        )

        self.history[
            "train_total_loss"
        ].append(metrics["total_loss"])

        self.history[
            "train_reconstruction_loss"
        ].append(
            metrics["reconstruction_loss"]
        )

        self.history[
            "train_domain_loss"
        ].append(metrics["domain_loss"])

        self.history[
            "train_masked_mae"
        ].append(metrics["masked_mae"])

        self.history[
            "train_masked_rmse"
        ].append(metrics["masked_rmse"])

        self.history[
            "train_domain_accuracy"
        ].append(
            metrics["domain_accuracy"]
        )

        self.history[
            "train_domain_balanced_accuracy"
        ].append(
            metrics[
                "domain_balanced_accuracy"
            ]
        )

        return metrics

    def validate_epoch(
        self,
        loaders,
        epoch_index=None,
    ):
        if epoch_index is None:
            epoch_index = self.current_epoch

        metrics = self._run_epoch(
            loaders=loaders,
            training=False,
            epoch_index=epoch_index,
        )

        self.history[
            "val_total_loss"
        ].append(metrics["total_loss"])

        self.history[
            "val_reconstruction_loss"
        ].append(
            metrics["reconstruction_loss"]
        )

        self.history[
            "val_domain_loss"
        ].append(metrics["domain_loss"])

        self.history[
            "val_masked_mae"
        ].append(metrics["masked_mae"])

        self.history[
            "val_masked_rmse"
        ].append(metrics["masked_rmse"])

        self.history[
            "val_domain_accuracy"
        ].append(
            metrics["domain_accuracy"]
        )

        self.history[
            "val_domain_balanced_accuracy"
        ].append(
            metrics[
                "domain_balanced_accuracy"
            ]
        )

        return metrics

    def _checkpoint_state(
        self,
        epoch,
    ):
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "epochs_without_improvement":
                self.epochs_without_improvement,
            "history": self.history,
            "config": self.config,
        }

    def save_checkpoint(
        self,
        path,
        epoch,
    ):
        parent = os.path.dirname(path)

        if parent:
            os.makedirs(
                parent,
                exist_ok=True,
            )

        torch.save(
            self._checkpoint_state(epoch),
            path,
        )

    def load_checkpoint(
        self,
        path,
        load_optimizer=True,
    ):
        checkpoint = torch.load(
            path,
            map_location="cpu",
        )

        self.model.load_state_dict(
            checkpoint["model"]
        )

        self.model.to(self.device)

        if (
            load_optimizer
            and "optimizer" in checkpoint
        ):
            self.optimizer.load_state_dict(
                checkpoint["optimizer"]
            )

            for optimizer_state in (
                self.optimizer.state.values()
            ):
                for key, value in (
                    optimizer_state.items()
                ):
                    if torch.is_tensor(value):
                        optimizer_state[key] = (
                            value.to(self.device)
                        )

        if (
            load_optimizer
            and "scheduler" in checkpoint
        ):
            self.scheduler.load_state_dict(
                checkpoint["scheduler"]
            )

        if (
            load_optimizer
            and "scaler" in checkpoint
        ):
            self.scaler.load_state_dict(
                checkpoint["scaler"]
            )

        self.best_val_loss = checkpoint.get(
            "best_val_loss",
            float("inf"),
        )

        self.epochs_without_improvement = (
            checkpoint.get(
                "epochs_without_improvement",
                0,
            )
        )

        self.history = checkpoint.get(
            "history",
            self.history,
        )

        self.current_epoch = checkpoint.get(
            "epoch",
            0,
        )

        return self.current_epoch

    def fit(
        self,
        train_loaders,
        val_loaders,
        start_epoch=0,
    ):
        self.logger.info(
            "Training on device: %s",
            self.device,
        )

        self.logger.info(
            "Mask ratio: %.3f",
            self.mask_ratio,
        )

        for epoch_index in range(
            start_epoch,
            self.num_epochs,
        ):
            self.current_epoch = epoch_index

            train_metrics = self.train_epoch(
                train_loaders,
                epoch_index=epoch_index,
            )

            val_metrics = self.validate_epoch(
                val_loaders,
                epoch_index=epoch_index,
            )

            current_learning_rate = (
                self.optimizer.param_groups[0][
                    "lr"
                ]
            )

            self.history[
                "learning_rate"
            ].append(
                current_learning_rate
            )

            self.history[
                "grl_lambda"
            ].append(
                train_metrics["grl_lambda"]
            )

            self.logger.info(
                "Epoch %d/%d "
                "train_loss=%.6f "
                "val_loss=%.6f "
                "train_reconstruction=%.6f "
                "val_reconstruction=%.6f "
                "train_domain_accuracy=%.4f "
                "val_domain_accuracy=%.4f "
                "lr=%.8f "
                "grl_lambda=%.4f",
                epoch_index + 1,
                self.num_epochs,
                train_metrics["total_loss"],
                val_metrics["total_loss"],
                train_metrics[
                    "reconstruction_loss"
                ],
                val_metrics[
                    "reconstruction_loss"
                ],
                train_metrics[
                    "domain_accuracy"
                ],
                val_metrics[
                    "domain_accuracy"
                ],
                current_learning_rate,
                train_metrics["grl_lambda"],
            )

            monitor_name = self.config.get(
                "checkpoint_monitor",
                "reconstruction_loss",
            )

            if monitor_name not in val_metrics:
                raise KeyError(
                    f"Unknown checkpoint monitor: {monitor_name}"
            )

            validation_loss = val_metrics[monitor_name]

            improved = (
                validation_loss
                < self.best_val_loss
            )

            if improved:
                self.best_val_loss = (
                    validation_loss
                )

                self.epochs_without_improvement = 0

                self.save_checkpoint(
                    self.best_checkpoint_path,
                    epoch_index + 1,
                )

                self.logger.info(
                    "Saved best checkpoint to %s",
                    self.best_checkpoint_path,
                )
            else:
                self.epochs_without_improvement += 1

            self.scheduler.step()

            self.save_checkpoint(
                self.last_checkpoint_path,
                epoch_index + 1,
            )

            save_json(
                self.history,
                self.history_path,
            )

            if (
                self.early_stopping_enabled
                and self.epochs_without_improvement
                >= self.patience
            ):
                self.logger.info(
                    "Early stopping after %d "
                    "epochs without improvement.",
                    self.epochs_without_improvement,
                )
                break

        return self.history