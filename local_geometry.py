import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def set_local_geometry_defaults(args):
    """Set the reference-neighborhood, triplet-sampling and loss parameters."""
    args.local_k = 10
    args.local_pca_dim = 32
    args.local_pca_fit_max = 20000
    args.local_max_triplets = 128
    args.local_negative_candidates = 32
    args.local_margin = 0.2


class ReferenceTriplets:
    def __init__(self, dataset, *, seed, k, pca_dim, pca_fit_max, max_triplets, negative_candidates):
        self.k = int(k)
        self.max_triplets = int(max_triplets)
        self.negative_candidates = int(negative_candidates)
        if min(self.k, self.max_triplets, self.negative_candidates, pca_dim, pca_fit_max) < 1:
            raise ValueError('Local triplet sizes must be positive')
        # Dedicated RNG: building/sampling topology must not alter the original
        # torch DataLoader shuffle, dropout, GAN prior or global NumPy streams.
        self.rng = np.random.default_rng(int(seed) + 104729)
        self.labels = dataset.labels.detach().cpu().numpy().astype(np.int64, copy=False)
        self.batches = dataset.onehot.argmax(dim=1).detach().cpu().numpy()
        self.barcodes = {str(b): i for i, b in enumerate(dataset.barcodes)}
        n = len(self.labels)
        if len(self.barcodes) != n:
            raise ValueError('Local triplet construction requires unique reference barcodes')
        if dataset.exp.ndim != 2 or len(dataset.exp) != n:
            raise ValueError('Reference expression/label alignment mismatch')
        self.positive = np.full((n, self.k), -1, dtype=np.int64)
        self.positive_count = np.zeros(n, dtype=np.int32)
        self.batch_groups = {}
        for b in np.unique(self.batches):
            rows = np.flatnonzero(self.batches == b)
            self.batch_groups[int(b)] = {
                int(c): rows[self.labels[rows] == c] for c in np.unique(self.labels[rows])
            }

        fit_n = min(n, int(pca_fit_max))
        dim = min(int(pca_dim), dataset.exp.shape[1], max(fit_n - 1, 0))
        if dim >= 1 and fit_n >= 2:
            fit_rows = (self.rng.choice(n, size=fit_n, replace=False)
                        if fit_n < n else np.arange(n))
            fit_x = dataset.exp[torch.as_tensor(fit_rows, dtype=torch.long)].detach().cpu().numpy()
            pca = PCA(n_components=dim, svd_solver='randomized',
                      random_state=int(seed) + 104729)
            pca.fit(fit_x)
            self.embedding = np.empty((n, dim), dtype=np.float32)
            for start in range(0, n, 2048):
                self.embedding[start:start + 2048] = pca.transform(
                    dataset.exp[start:start + 2048].detach().cpu().numpy())
            del fit_x
        else:
            self.embedding = dataset.exp.detach().cpu().numpy().copy()
            dim = self.embedding.shape[1]

        self.eligible = np.zeros(n, dtype=bool)
        group_report = []
        for b, groups in self.batch_groups.items():
            for c, rows in groups.items():
                enough = len(rows) >= 2 and len(groups) >= 2
                group_report.append({'batch_id': b, 'label_id': c, 'n_cells': len(rows),
                                     'eligible_cells': len(rows) if enough else 0})
                if not enough:
                    continue
                count = min(self.k, len(rows) - 1)
                # Query a bounded row chunk. Exclude self by INDEX (not by the
                # first returned neighbor), including when expression duplicates.
                nn = NearestNeighbors(n_neighbors=count + 1, metric='euclidean', n_jobs=1)
                nn.fit(self.embedding[rows])
                for start in range(0, len(rows), 512):
                    block_rows = rows[start:start + 512]
                    neighbors = nn.kneighbors(self.embedding[block_rows], return_distance=False)
                    for row, candidates in zip(block_rows, rows[neighbors]):
                        candidates = candidates[candidates != row][:count]
                        self.positive[row, :len(candidates)] = candidates
                        self.positive_count[row] = len(candidates)
                        self.eligible[row] = bool(len(candidates))
        self.report = {
            'topology_source': 'training reference expression only; no query access',
            'positive_rule': 'same batch and label; one of k nearest reference-PCA neighbors, excluding self',
            'negative_rule': 'same batch, different label; sample candidates then randomly select among up to eight nearest in reference PCA',
            'n_reference': n, 'n_eligible': int(self.eligible.sum()),
            'eligible_fraction': float(self.eligible.mean()) if n else 0.0,
            'pca_components': dim, 'pca_fit_reference_n': fit_n,
            'pca_fit_max': int(pca_fit_max), 'k': self.k,
            'max_triplets_per_step': self.max_triplets,
            'negative_candidates': self.negative_candidates,
            'seed': int(seed), 'groups': group_report,
        }

    def save_report(self, path):
        Path(path).write_text(json.dumps(self.report, indent=2) + '\n')

    def sample(self, barcodes):
        """Return reference indices (anchor, positive, negative), at most budget."""
        anchors = np.asarray([self.barcodes[str(b)] for b in barcodes], dtype=np.int64)
        anchors = anchors[self.eligible[anchors]]
        if len(anchors) > self.max_triplets:
            anchors = self.rng.choice(anchors, size=self.max_triplets, replace=False)
        triples = np.empty((len(anchors), 3), dtype=np.int64)
        for row, a in enumerate(anchors):
            p = self.positive[a, self.rng.integers(self.positive_count[a])]
            groups = self.batch_groups[int(self.batches[a])]
            other_labels = [c for c in groups if c != int(self.labels[a])]
            # Class-uniform candidate sampling is confined to this auxiliary
            # branch. The original GAN/CE minibatch sampling stays untouched.
            labels = self.rng.choice(other_labels, size=self.negative_candidates)
            candidates = np.asarray([self.rng.choice(groups[int(c)]) for c in labels])
            candidates = np.unique(candidates)
            distance = ((self.embedding[candidates] - self.embedding[a]) ** 2).sum(axis=1)
            local_pool = candidates[np.argsort(distance, kind='stable')[:min(8, len(candidates))]]
            negative = int(self.rng.choice(local_pool))
            triples[row] = (a, p, negative)
        return triples


def latent_triplet_loss(z, margin):
    """z has shape (n_triplets, 3, latent_dim); distance uses exported raw z."""
    if z.ndim != 3 or z.shape[1] != 3 or z.shape[2] == 0:
        raise ValueError('Expected (n_triplets, 3, latent_dim)')
    if margin < 0 or not np.isfinite(margin):
        raise ValueError('Triplet margin must be finite and nonnegative')
    if len(z) == 0:
        return z.sum() * 0.0, 0.0
    positive_distance = (z[:, 0] - z[:, 1]).square().mean(dim=1)
    negative_distance = (z[:, 0] - z[:, 2]).square().mean(dim=1)
    violations = positive_distance - negative_distance + margin
    return violations.clamp_min(0).mean(), float((violations.detach() > 0).float().mean())


def encode_triplet_loss(encoder, dataset, triples, device, margin):
    """Deterministic E forward, with gradients and all original modes restored."""
    if not len(triples):
        p = next(encoder.parameters())
        return p.sum() * 0.0, 0.0
    x = dataset.exp[torch.as_tensor(triples.reshape(-1), dtype=torch.long)].to(device)
    modes = {module: module.training for module in encoder.modules()}
    encoder.eval()  # Disable dropout and spectral-norm power iteration, not autograd.
    try:
        z = encoder(x).reshape(len(triples), 3, -1)
        return latent_triplet_loss(z, margin=margin)
    finally:
        for module, mode in modes.items():
            module.training = mode


def ramp_weight(epoch, warmup, ramp):
    """Return the fraction of the full loss weight at this zero-based epoch."""
    if epoch < warmup:
        return 0.0
    return min((epoch - warmup + 1) / max(ramp, 1), 1.0)
