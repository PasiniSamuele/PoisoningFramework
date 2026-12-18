"""Activation Clustering (Chen et al., 2018) and Spectral Signatures (Tran et
al., NeurIPS 2018) on the PoolDetector scaffolding (splits_v1).

Both are training-set cleansers: they inspect a labelled set and group it by
the label a cleanser would see (clean: true label, poisoned: the attack target
class). The inspected set is the test fold plus the scored calibration images
(all clean); counts are taken on the test fold only. Same algorithms as
detection_pretrain/ac.py and detection_pretrain/spectral.py:

AC: layer4 activations (flattened), per label: centre, FastICA to nb_dims
    components, 2-means; the smaller cluster is flagged if it holds less than
    size_threshold (35%) of the label (relative-size criterion).
    score = dist(majority centroid) - dist(minority centroid).
Spectral: layer4 activations, per label: centre, top right singular vector,
    outlier score |<x - mean, v>|; the top (100 - percentile)% = 15% per label
    are flagged (1.5 * eps with eps = 10%, as in the paper).
    score = within-label percentile rank of the outlier score.
Labels with a single inspected input are not clustered and get a neutral score
(AC 0, Spectral 0.5), counted in `unscored`.
"""
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import FastICA

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector


class _Activations(PoolDetector):
    @torch.no_grad()
    def activations(self, model, pool, layer_name='layer4'):
        store = {}
        layer = dict(model.named_modules())[layer_name]
        hook = layer.register_forward_hook(lambda m, i, o: store.__setitem__('f', o.detach()))
        out = []
        for x, _ in pool.loader():
            model(x.to(self.args.device))
            out.append(store['f'].flatten(1).cpu())
        hook.remove()
        return torch.cat(out).numpy().astype(np.float64)


class PoolAC(_Activations):
    FOLDER = 'ac_pretrain'
    DEFAULT_YAML = './config/detection/v1/ac.yaml'
    SCORE_DEFINITION = ('AC k-means margin in ICA space within the given label: dist(majority centroid) - '
                        'dist(minority centroid)')
    DEFAULT_RULE = 'minority cluster flagged if < 35% of the label (relative-size criterion)'

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--nb_dims', type=int)
        p.add_argument('--nb_clusters', type=int)
        p.add_argument('--size_threshold', type=float)

    def detect(self, model, pool):
        a = self.args
        feats = self.activations(model, pool)
        lab = pool.given_labels
        score = np.zeros(len(pool))
        flagged = np.zeros(len(pool), dtype=bool)
        unscored = np.zeros(len(pool), dtype=np.int8)
        minority_frac = np.full(len(pool), np.nan)
        for c in np.unique(lab):
            idx = np.where(lab == c)[0]
            if len(idx) <= max(1, a.nb_dims):
                unscored[idx] = 1
                continue
            X = feats[idx] - feats[idx].mean(0)
            Z = FastICA(n_components=a.nb_dims, random_state=a.random_seed, whiten='unit-variance').fit_transform(X)
            km = KMeans(n_clusters=a.nb_clusters, random_state=a.random_seed, n_init=10).fit(Z)
            clean_label = 1 if km.labels_.sum() >= len(km.labels_) / 2. else 0
            out = km.labels_ != clean_label
            frac = out.mean()
            score[idx] = np.linalg.norm(Z - km.cluster_centers_[clean_label], axis=1) - \
                np.linalg.norm(Z - km.cluster_centers_[1 - clean_label], axis=1)
            minority_frac[idx] = frac
            if frac < a.size_threshold:
                flagged[idx[out]] = True
        info = {'nb_dims': a.nb_dims, 'nb_clusters': a.nb_clusters, 'size_threshold': a.size_threshold,
                'inspected_set': 'test fold + calibration images'}
        return score, flagged, {'unscored': unscored, 'minority_frac': minority_frac, 'given_label': lab}, info


class PoolSpectral(_Activations):
    FOLDER = 'spectral_pretrain'
    DEFAULT_YAML = './config/detection/v1/spectral.yaml'
    SCORE_DEFINITION = 'Spectral within-label percentile rank (0..1) of the top-singular-vector outlier score'
    DEFAULT_RULE = 'top 15% outlier scores per label (1.5 * eps, eps = 10%; paper rule)'

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--target_layer', type=str)
        p.add_argument('--percentile', type=float)

    def detect(self, model, pool):
        a = self.args
        feats = self.activations(model, pool, a.target_layer)
        lab = pool.given_labels
        rank = np.full(len(pool), 0.5)
        raw = np.zeros(len(pool))
        flagged = np.zeros(len(pool), dtype=bool)
        unscored = np.zeros(len(pool), dtype=np.int8)
        for c in np.unique(lab):
            idx = np.where(lab == c)[0]
            if len(idx) <= 1:
                unscored[idx] = 1
                continue
            X = feats[idx]
            _, _, v = np.linalg.svd(X - X.mean(0, keepdims=True), full_matrices=False)
            s = np.abs(X @ v[0])  # as in the BackdoorBench script: projection of the (uncentred) activations
            raw[idx] = s
            rank[idx] = (rankdata(s, method='average') - 1) / (len(s) - 1)
            flagged[idx[s > np.percentile(s, a.percentile)]] = True
        info = {'percentile': a.percentile, 'target_layer': a.target_layer,
                'inspected_set': 'test fold + calibration images'}
        return rank, flagged, {'raw_score': raw, 'unscored': unscored, 'given_label': lab}, info


if __name__ == '__main__':
    which = sys.argv.pop(1)
    {'ac': PoolAC, 'spectral': PoolSpectral}[which].main()
