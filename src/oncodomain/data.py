import torch
from torch.utils.data import Dataset, DataLoader

COL_OS_DAYS       = 2
COL_OS_EVENT      = 3
COL_CANCER_TYPE   = 4
COL_DOMAIN        = 5
COL_TUMOR_STATUS  = 6
COL_SURVIVAL_MASK = 7

N_GENES = 18253

class OncoDataset(Dataset):
    def __init__(self, x_path, metadata_path):
        self.expression = torch.load(x_path)
        metadata = torch.load(metadata_path)

        self.cancer_label   = metadata[:, COL_CANCER_TYPE].long()
        self.tumor_label    = metadata[:, COL_TUMOR_STATUS].long()
        self.domain_label   = metadata[:, COL_DOMAIN].long()
        self.survival_time  = metadata[:, COL_OS_DAYS].float()
        self.survival_event = metadata[:, COL_OS_EVENT].float()
        self.survival_mask  = metadata[:, COL_SURVIVAL_MASK].bool()

        self.gene_tokens = torch.arange(N_GENES)

        assert self.expression.shape[0] == metadata.shape[0], \
            "X and metadata have different numbers of rows!"

    def __len__(self):
        return self.expression.shape[0]

    def __getitem__(self, i):
        return {
            "gene_tokens":       self.gene_tokens,
            "expression_values": self.expression[i],
            "tumor_label":       self.tumor_label[i],
            "cancer_label":      self.cancer_label[i],
            "domain_label":      self.domain_label[i],
            "survival_time":     self.survival_time[i],
            "survival_event":    self.survival_event[i],
            "survival_mask":     self.survival_mask[i],
        }

class ExpressionOnlyDataset(Dataset):
    def __init__(self, x_path, metadata_path):
        self.expression = torch.load(x_path)
        metadata = torch.load(metadata_path)
        self.domain_label = metadata[:, COL_DOMAIN].long()
        self.gene_tokens = torch.arange(N_GENES)
        assert self.expression.shape[0] == metadata.shape[0], \
            "X and metadata have different numbers of rows!"

    def __len__(self):
        return self.expression.shape[0]

    def __getitem__(self, i):
        return {
            "gene_tokens":       self.gene_tokens,
            "expression_values": self.expression[i],
            "domain_label":      self.domain_label[i],
        }


def make_loaders(config):
    paths = config["data_paths"]
    batch_size = config["batch_size"]

    mmd_train    = OncoDataset(paths["mmd_train_x"], paths["mmd_train_metadata"])
    mmd_val      = OncoDataset(paths["mmd_val_x"],   paths["mmd_val_metadata"])
    rnaseq_train = ExpressionOnlyDataset(paths["rnaseq_train_x"], paths["rnaseq_train_metadata"])
    rnaseq_test  = OncoDataset(paths["rnaseq_test_x"], paths["rnaseq_test_metadata"])

    return {
        "mmd_train":    DataLoader(mmd_train,    batch_size=batch_size, shuffle=True),
        "mmd_val":      DataLoader(mmd_val,      batch_size=batch_size, shuffle=False),
        "rnaseq_train": DataLoader(rnaseq_train, batch_size=batch_size, shuffle=True),
        "rnaseq_test":  DataLoader(rnaseq_test,  batch_size=batch_size, shuffle=False),
    }