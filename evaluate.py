import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn import metrics
from munkres import Munkres


def kmeans_evaluate(features, labels, n_clusters):
    features_cat = F.normalize(features, dim=-1).cpu().numpy()
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    pred = kmeans.fit_predict(features_cat)
    np_labels = labels.cpu().numpy()
    nmi = metrics.normalized_mutual_info_score(np_labels, pred)
    ari = metrics.adjusted_rand_score(np_labels, pred)
    f = metrics.fowlkes_mallows_score(np_labels, pred)
    pred_adjusted = get_y_preds(np_labels, pred, n_clusters)
    acc = metrics.accuracy_score(pred_adjusted, np_labels)
    return {"acc": acc, "nmi": nmi, "ari": ari, "f": f}


def calculate_cost_matrix(C, n_clusters):
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for j in range(n_clusters):
        s = np.sum(C[:, j])
        for i in range(n_clusters):
            cost_matrix[j, i] = s - C[i, j]
    return cost_matrix


def get_y_preds(y_true, cluster_assignments, n_clusters):
    confusion_matrix = metrics.confusion_matrix(y_true, cluster_assignments)
    cost_matrix = calculate_cost_matrix(confusion_matrix, n_clusters)
    indices = Munkres().compute(cost_matrix)
    kmeans_to_true = np.zeros(n_clusters)
    for i in range(n_clusters):
        kmeans_to_true[i] = indices[i][1]
    if np.min(cluster_assignments) != 0:
        cluster_assignments = cluster_assignments - np.min(cluster_assignments)
    return kmeans_to_true[cluster_assignments]


def evaluate_model(
    model, dataset, device, n_classes, n_views, teacher_prototypes=None, batch_size=256
):
    model.eval()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, pin_memory=True, drop_last=False
    )
    all_features = []
    all_labels = []
    with torch.no_grad():
        for _, views, mask, labels in loader:
            views = [v.to(device) for v in views]
            mask = mask.to(device)
            if hasattr(model, "extract_features"):
                if teacher_prototypes is not None:
                    feats = model.extract_features(views, mask, teacher_prototypes)
                elif getattr(model, "supports_observation_mask", False):
                    feats = model.extract_features(views, mask)
                else:
                    feats = model.extract_features(views)
            else:
                z = model(views)
                if isinstance(z, dict):
                    feats = z["features"]
                else:
                    feats = z
            cat_feat = torch.cat([F.normalize(f, dim=-1) for f in feats], dim=-1)
            all_features.append(cat_feat.cpu())
            all_labels.append(labels)
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return kmeans_evaluate(features, labels, n_classes)
