# Layer2_Optimization/hrp.py

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

def correl_dist(corr):
    return np.sqrt(0.5 * (1 - corr))

def get_quasi_diag(link):
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    while sort_ix.max() >= link.shape[0]:
        sort_ix.index = range(sort_ix.shape[0])
        for i in sort_ix[sort_ix >= link.shape[0]].index:
            node = sort_ix[i]
            left = link[node - link.shape[0], 0]
            right = link[node - link.shape[0], 1]
            sort_ix = sort_ix.drop(i)
            sort_ix = sort_ix.append(pd.Series([left, right]), ignore_index=True)
    return sort_ix.tolist()

def get_cluster_var(cov, items):
    sub_cov = cov[np.ix_(items, items)]
    w = np.repeat(1.0 / sub_cov.shape[0], sub_cov.shape[0])
    return float(w.T @ sub_cov @ w)

def hrp_allocation(cov):
    cov = np.asarray(cov)
    std = np.sqrt(np.diag(cov))
    outer = np.outer(std, std)
    corr = cov / outer
    corr = np.nan_to_num(corr, nan=0.0)

    dist = correl_dist(corr)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method='single')
    sort_ix = get_quasi_diag(link)
    sort_ix = [int(i) for i in sort_ix if i < cov.shape[0]]

    weights = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]

    while len(clusters) > 0:
        cluster = clusters.pop(0)
        if len(cluster) == 1:
            continue
        split = int(len(cluster) // 2)
        left = cluster[:split]
        right = cluster[split:]
        left_var = get_cluster_var(cov, left)
        right_var = get_cluster_var(cov, right)
        alpha = 1 - left_var / (left_var + right_var + 1e-10)
        weights[left] = weights[left] * alpha
        weights[right] = weights[right] * (1 - alpha)
        clusters.append(left)
        clusters.append(right)

    w = np.zeros(cov.shape[0])
    for idx in weights.index:
        w[idx] = float(weights[idx])
    if w.sum() == 0:
        w[:] = 1.0 / cov.shape[0]
    else:
        w /= w.sum()
    return w
