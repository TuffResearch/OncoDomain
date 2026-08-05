import torch
from torch.utils.data import DataLoader, Dataset


COL_OS_DAYS = 2
COL_OS_EVENT = 3
COL_CANCER_TYPE = 4
COL_DOMAIN = 5
COL_TUMOR_STATUS = 6
COL_SURVIVAL_MASK = 7

MIN_METADATA_COLUMNS = 8


class OncoDataset(Dataset):
    def __init__(
        self,
        expression_path,
        metadata_path,
        n_genes,
    ):
        self.expression = torch.load(
            expression_path,
            map_location="cpu",
        ).float()

        metadata = torch.load(
            metadata_path,
            map_location="cpu",
        )

        if self.expression.ndim != 2:
            raise ValueError(
                "Expression tensor must have shape "
                "[n_samples, n_genes]."
            )

        if metadata.ndim != 2:
            raise ValueError(
                "Metadata tensor must have shape "
                "[n_samples, n_metadata_columns]."
            )

        if self.expression.shape[0] != metadata.shape[0]:
            raise ValueError(
                "Expression and metadata tensors contain "
                "different numbers of samples."
            )

        if self.expression.shape[1] != n_genes:
            raise ValueError(
                f"Expression tensor contains "
                f"{self.expression.shape[1]} genes, "
                f"but config specifies {n_genes}."
            )

        if metadata.shape[1] < MIN_METADATA_COLUMNS:
            raise ValueError(
                f"Metadata must contain at least "
                f"{MIN_METADATA_COLUMNS} columns."
            )

        self.cancer_label = metadata[
            :, COL_CANCER_TYPE
        ].long()

        self.tumor_label = metadata[
            :, COL_TUMOR_STATUS
        ].long()

        self.domain_label = metadata[
            :, COL_DOMAIN
        ].long()

        self.survival_time = metadata[
            :, COL_OS_DAYS
        ].float()

        self.survival_event = metadata[
            :, COL_OS_EVENT
        ].float()

        self.survival_mask = metadata[
            :, COL_SURVIVAL_MASK
        ].bool()

        self.gene_tokens = torch.arange(
            n_genes,
            dtype=torch.long,
        )

    def __len__(self):
        return self.expression.shape[0]

    def __getitem__(self, index):
        return {
            "gene_tokens": self.gene_tokens,
            "expression_values": self.expression[index],
            "domain_label": self.domain_label[index],
            "cancer_label": self.cancer_label[index],
            "tumor_label": self.tumor_label[index],
            "survival_time": self.survival_time[index],
            "survival_event": self.survival_event[index],
            "survival_mask": self.survival_mask[index],
        }


def make_loaders(config):
    paths = config["data_paths"]
    n_genes = config["n_genes"]

    datasets = {
        "mmd_train": OncoDataset(
            paths["mmd_train_x"],
            paths["mmd_train_metadata"],
            n_genes,
        ),
        "mmd_val": OncoDataset(
            paths["mmd_val_x"],
            paths["mmd_val_metadata"],
            n_genes,
        ),
        "rnaseq_train": OncoDataset(
            paths["rnaseq_train_x"],
            paths["rnaseq_train_metadata"],
            n_genes,
        ),
        "rnaseq_test": OncoDataset(
            paths["rnaseq_test_x"],
            paths["rnaseq_test_metadata"],
            n_genes,
        ),
    }

    common_options = {
        "batch_size": config["batch_size"],
        "num_workers": config.get("num_workers", 0),
        "pin_memory": config.get("pin_memory", False),
    }

    return {
        "mmd_train": DataLoader(
            datasets["mmd_train"],
            shuffle=True,
            drop_last=config.get(
                "drop_last_train",
                False,
            ),
            **common_options,
        ),
        "mmd_val": DataLoader(
            datasets["mmd_val"],
            shuffle=False,
            drop_last=False,
            **common_options,
        ),
        "rnaseq_train": DataLoader(
            datasets["rnaseq_train"],
            shuffle=True,
            drop_last=config.get(
                "drop_last_train",
                False,
            ),
            **common_options,
        ),
        "rnaseq_test": DataLoader(
            datasets["rnaseq_test"],
            shuffle=False,
            drop_last=False,
            **common_options,
        ),
    }