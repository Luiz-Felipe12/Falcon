"""Three preprocessing treatments used by the pilot."""
import numpy as np

def density_weights(y, z, bins=20):
    """Binned approximation to FairReweighing's p(z)p(y)/p(z,y)."""
    y, z = np.asarray(y, float), np.asarray(z, int)
    edges = np.quantile(y, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    labels = np.searchsorted(edges, y, side="right") - 1
    pz = np.bincount(z, minlength=2) / len(y); py = np.bincount(labels, minlength=len(edges) - 1) / len(y)
    joint = np.zeros((2, len(py)))
    for group, label in zip(z, labels): joint[group, label] += 1
    joint /= len(y)
    weights = pz[z] * py[labels] / np.maximum(joint[z, labels], 1 / len(y) ** 2)
    return weights / weights.mean()

def quantile_align_targets(y, z, seed):
    """Map each training group's empirical quantiles to the aggregate target."""
    y = np.asarray(y, float); aggregate = np.sort(y); repaired = y.copy()
    for group in np.unique(z):
        members = np.flatnonzero(z == group)
        ranks = np.argsort(np.argsort(y[members], kind="mergesort"), kind="mergesort")
        positions = ((ranks + 0.5) / len(members) * len(aggregate) - 0.5).round().astype(int)
        repaired[members] = aggregate[np.clip(positions, 0, len(aggregate) - 1)]
    return repaired
