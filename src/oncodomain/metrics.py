import numpy as np
import torch

from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def masked_reconstruction_metrics(
    reconstructed_expression,
    target_expression,
    mask,
):
    mask = mask.bool()

    if not mask.any().item():
        return {
            "masked_mae": float("nan"),
            "masked_mse": float("nan"),
            "masked_rmse": float("nan"),
        }

    errors = (
        reconstructed_expression[mask].float()
        - target_expression[mask].float()
    )

    mae = errors.abs().mean()
    mse = errors.square().mean()

    return {
        "masked_mae": float(
            mae.detach().cpu()
        ),
        "masked_mse": float(
            mse.detach().cpu()
        ),
        "masked_rmse": float(
            torch.sqrt(mse).detach().cpu()
        ),
    }


def domain_metrics(
    domain_logits,
    domain_labels,
):
    labels = _to_numpy(
        domain_labels
    ).astype(int)

    if labels.size == 0:
        return {
            "domain_accuracy": float("nan"),
            "domain_balanced_accuracy":
                float("nan"),
        }

    predictions = _to_numpy(
        domain_logits.argmax(dim=1)
    ).astype(int)

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    if np.unique(labels).size < 2:
        balanced_accuracy = float("nan")
    else:
        balanced_accuracy = (
            balanced_accuracy_score(
                labels,
                predictions,
            )
        )

    return {
        "domain_accuracy": float(accuracy),
        "domain_balanced_accuracy": float(
            balanced_accuracy
        ),
    }


def label_separation_metrics(
    embeddings,
    labels,
):
    embeddings = _to_numpy(
        embeddings
    )

    labels = _to_numpy(
        labels
    ).astype(int)

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must have shape "
            "[n_samples, embedding_dimension]."
        )

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            "Embeddings and labels must contain "
            "the same number of samples."
        )

    unique_labels = np.unique(labels)

    valid = (
        embeddings.shape[0] >= 2
        and 2 <= unique_labels.size
        < embeddings.shape[0]
    )

    if not valid:
        return {
            "silhouette_score": float("nan"),
            "davies_bouldin_score":
                float("nan"),
            "calinski_harabasz_score":
                float("nan"),
        }

    return {
        "silhouette_score": float(
            silhouette_score(
                embeddings,
                labels,
            )
        ),
        "davies_bouldin_score": float(
            davies_bouldin_score(
                embeddings,
                labels,
            )
        ),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(
                embeddings,
                labels,
            )
        ),
    }


def kmeans_label_metrics(
    embeddings,
    labels,
    n_clusters=None,
    random_state=42,
):
    embeddings = _to_numpy(
        embeddings
    )

    labels = _to_numpy(
        labels
    ).astype(int)

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must have shape "
            "[n_samples, embedding_dimension]."
        )

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            "Embeddings and labels must contain "
            "the same number of samples."
        )

    if n_clusters is None:
        n_clusters = np.unique(labels).size

    if n_clusters < 2:
        return {
            "adjusted_rand_index": float("nan"),
            "normalized_mutual_information":
                float("nan"),
        }

    if embeddings.shape[0] < n_clusters:
        raise ValueError(
            "Number of samples must be at least "
            "the number of clusters."
        )

    predicted_clusters = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    ).fit_predict(embeddings)

    return {
        "adjusted_rand_index": float(
            adjusted_rand_score(
                labels,
                predicted_clusters,
            )
        ),
        "normalized_mutual_information": float(
            normalized_mutual_info_score(
                labels,
                predicted_clusters,
            )
        ),
    }