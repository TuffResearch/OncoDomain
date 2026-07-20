import torch
from torch.utils.data import Dataset, DataLoader


COL_OS_DAYS = 2
COL_OS_EVENT = 3
COL_CANCER_TYPE = 4
COL_DOMAIN = 5
COL_TUMOR_STATUS = 6
COL_SURVIVAL_MASK = 7


class OncoDataset(Dataset):
    def __init__(self, x_path, metadata_path, n_genes):
        self.expression = torch.load(
            x_path,
            map_location="cpu",
        ).float()

        metadata = torch.load(
            metadata_path,
            map_location="cpu",
        )

        self.cancer_label = metadata[
            :, COL_CANCER_TYPE
        ].long()

        self.tumor_label = metadata[
            :, COL_TUMOR_STATUS
        ].float()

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
            "tumor_label": self.tumor_label[index],
            "cancer_label": self.cancer_label[index],
            "domain_label": self.domain_label[index],
            "survival_time": self.survival_time[index],
            "survival_event": self.survival_event[index],
            "survival_mask": self.survival_mask[index],
        }


class ExpressionOnlyDataset(Dataset):
    def __init__(self, x_path, metadata_path, n_genes):
        self.expression = torch.load(
            x_path,
            map_location="cpu",
        ).float()

        metadata = torch.load(
            metadata_path,
            map_location="cpu",
        )

        self.domain_label = metadata[
            :, COL_DOMAIN
        ].long()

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
        }


def make_loaders(config):
    paths = config["data_paths"]

    batch_size = config["batch_size"]
    n_genes = config["n_genes"]

    mmd_train = OncoDataset(
        paths["mmd_train_x"],
        paths["mmd_train_metadata"],
        n_genes,
    )

    mmd_val = OncoDataset(
        paths["mmd_val_x"],
        paths["mmd_val_metadata"],
        n_genes,
    )

    rnaseq_train = ExpressionOnlyDataset(
        paths["rnaseq_train_x"],
        paths["rnaseq_train_metadata"],
        n_genes,
    )

    rnaseq_test = OncoDataset(
        paths["rnaseq_test_x"],
        paths["rnaseq_test_metadata"],
        n_genes,
    )

    loader_options = {
        "batch_size": batch_size,
        "num_workers": config.get("num_workers", 0),
        "pin_memory": config.get(
            "pin_memory",
            config.get("device") == "cuda",
        ),
    }

    return {
        "mmd_train": DataLoader(
            mmd_train,
            shuffle=True,
            **loader_options,
        ),
        "mmd_val": DataLoader(
            mmd_val,
            shuffle=False,
            **loader_options,
        ),
        "rnaseq_train": DataLoader(
            rnaseq_train,
            shuffle=True,
            **loader_options,
        ),
        "rnaseq_test": DataLoader(
            rnaseq_test,
            shuffle=False,
            **loader_options,
        ),
    }
