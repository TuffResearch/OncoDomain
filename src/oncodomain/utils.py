import csv
import json
import logging
import os
import random
import time

import numpy as np
import torch
import yaml


def _create_parent_folder(path):
    """
    Create the parent directory for a file path.

    Does nothing when the file is located directly in the current directory.
    """
    parent = os.path.dirname(path)

    if parent:
        os.makedirs(parent, exist_ok=True)


def load_config(path):
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(f"Configuration file is empty: {path}")

    return config


def set_seed(seed=42):
    """
    Set random seeds for Python, NumPy, and PyTorch.

    This improves reproducibility but does not guarantee identical results
    for every CUDA operation.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer="auto"):
    """Select the requested computation device."""
    prefer = prefer.lower()

    if prefer == "cpu":
        return torch.device("cpu")

    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but no CUDA-compatible GPU is available."
            )

        return torch.device("cuda")

    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    raise ValueError(
        f"Unsupported device option: {prefer}. "
        "Expected 'auto', 'cuda', or 'cpu'."
    )


def create_folders(config):
    """Create checkpoint and result directories."""
    os.makedirs(
        config["checkpoint_paths"]["save_dir"],
        exist_ok=True,
    )

    os.makedirs(
        config["results_paths"]["results_dir"],
        exist_ok=True,
    )

    os.makedirs(
        config["results_paths"]["tables_dir"],
        exist_ok=True,
    )

    os.makedirs(
        config["results_paths"]["figures_dir"],
        exist_ok=True,
    )


def save_checkpoint(model, optimizer, epoch, path):
    """Save model and optimizer states."""
    _create_parent_folder(path)

    checkpoint = {
        "model": model.state_dict(),
        "epoch": epoch,
    }

    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, path):
    """Load model and optional optimizer states."""
    checkpoint = torch.load(
        path,
        map_location="cpu",
    )

    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint.get("epoch", 0)


def save_json(data, path):
    """Save data as formatted JSON."""
    _create_parent_folder(path)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_csv(rows, path, header=None):
    """Save rows to a CSV file."""
    _create_parent_folder(path)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if header is not None:
            writer.writerow(header)

        writer.writerows(rows)


def get_logger(name="oncodomain", log_file=None):
    """Create or retrieve a console and optional file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    has_console_handler = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )

    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        _create_parent_folder(log_file)
        absolute_log_path = os.path.abspath(log_file)

        has_matching_file_handler = any(
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == absolute_log_path
            for handler in logger.handlers
        )

        if not has_matching_file_handler:
            file_handler = logging.FileHandler(
                log_file,
                encoding="utf-8",
            )

            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


class Timer:
    """Simple elapsed-time utility."""

    def __init__(self):
        self.start_time = None

    def start(self):
        self.start_time = time.perf_counter()

    def stop(self):
        if self.start_time is None:
            return 0.0

        elapsed_time = time.perf_counter() - self.start_time
        self.start_time = None

        return elapsed_time
