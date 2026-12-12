"""Zero-GS score and deployment diagnostics. Rows are stages, columns are hosts."""
import numpy as np


def decompose(mu):
    """Two-way population variances and RMS contrasts over distinct pairs.

    A swap changes (i,j),(k,l) to (i,l),(k,j). Row and column terms cancel.
    Constant scores have no variation, so all variance shares are reported as 0.
    """
    x = np.asarray(mu)
    if x.ndim != 2 or min(x.shape) < 2 or x.dtype.kind not in 'fiu':
        raise ValueError("Expected real scores on at least two stages and two hosts")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite scores")
    m, n = x.shape
    with np.errstate(over='raise', invalid='raise'):
        # Subtract a reference first so identical floating-point scores center exactly.
        centered = x - x[0, 0]
        centered -= centered.mean()
        row, col = centered.mean(1, keepdims=True), centered.mean(0, keepdims=True)
        rv, cv, iv = (float(np.mean(a**2)) for a in (row, col, centered - row - col))
        total = float(np.mean(centered**2))
        if not np.isclose(rv + cv + iv, total, rtol=1e-12, atol=0):
            raise ArithmeticError("Nonorthogonal variance decomposition")
        return dict(global_mean=float(x.mean()), total_variance=total,
                    row_variance=rv, column_variance=cv, interaction_variance=iv,
                    row_share=rv / total if total else 0.,
                    column_share=cv / total if total else 0.,
                    interaction_share=iv / total if total else 0.,
                    same_stage_rms=float(np.sqrt(2 * n / (n - 1) * (cv + iv))),
                    swap_rms=float(np.sqrt(4 * m * n / ((m - 1) * (n - 1)) * iv)))


def _distances(x, y):
    diff = np.count_nonzero(x ^ y, axis=(1, 2))
    union = np.count_nonzero(x | y, axis=(1, 2))
    return float(diff.mean()), float(np.mean(diff / np.maximum(union, 1)))


def compare(mean, samples):
    """Four draws, six unordered pairs. Hamming counts bits; Jaccard is distance.

    For independent draws the marginal error estimates sum((P(bit)-mean_bit)^2).
    The Hamming decomposition counts both removed and added bits of each move.
    """
    x, y = np.asarray(mean), np.asarray(samples)
    if (x.ndim != 2 or not x.size or y.shape != (4, *x.shape)
            or x.dtype != np.bool_ or y.dtype != np.bool_):
        raise ValueError("Expected one boolean matrix and four matching boolean samples")
    h, j = _distances(x, y)
    a, b = np.triu_indices(len(y), k=1)
    pair_h, pair_j = _distances(y[a], y[b])
    change = y.sum(axis=2) - x.sum(axis=1)
    net = float(np.abs(change.sum(axis=1)).mean())
    by_stage = float(np.abs(change).sum(axis=1).mean())
    return dict(mean_hamming=h, pair_hamming=pair_h, marginal_error=h - pair_h / 2,
                mean_jaccard=j, pair_jaccard=pair_j,
                net_count_bits=net, stage_transfer_bits=by_stage - net,
                within_stage_bits=h - by_stage)
