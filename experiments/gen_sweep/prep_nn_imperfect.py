"""Pack the archived LMMSE imperfect-CSI data into a small npz for transformer inference.

Saves, for every CSI mode (perfect/fixed/tracking), the per-channel per-SNR spectral
features (log singular values, the attention expert's token source), the interpolated
simulated SVD-UCD and SVD-GMD crossings, NMSE, and the SNR grid.
"""
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[2] / 'paper/wcl/data/final_results.npz'
OUT = 'results/nn_imperfect_input.npz'


def crossing(snrs, y):
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if not len(c):
        return np.nan
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j]))


def main():
    z = np.load(DATA)
    snrs = np.asarray(z['snrs'], float)
    methods = [str(x) for x in z['methods']]
    i_svd, i_gmd, i_ucd = (methods.index(m) for m in ('svd', 'gmd', 'ucd'))
    idx = np.asarray(z['test_indices'], int)
    n = len(idx)
    logs = np.stack([z['features'][m][idx, :, :32] for m in range(3)])     # (3,n,13,32) log sigma of design channel
    nmse = np.stack([z['nmse'][m][idx] for m in range(3)])                 # (3,n,13)
    ref_g = np.full((3, n), np.nan); ref_u = np.full((3, n), np.nan)
    for mi in range(3):
        rate = z['rate'][mi][idx]
        ref_g[mi] = [crossing(snrs, rate[i, :, i_gmd] - rate[i, :, i_svd]) for i in range(n)]
        ref_u[mi] = [crossing(snrs, rate[i, :, i_ucd] - rate[i, :, i_svd]) for i in range(n)]
    np.savez_compressed(OUT, snrs=snrs, logs=logs, nmse=nmse,
                        ref_gmd=ref_g, ref_ucd=ref_u,
                        modes=np.array(['perfect', 'fixed', 'tracking'])[:, None])
    print('WROTE', OUT, 'logs', logs.shape, 'refs', ref_u.shape,
          '\n  ref_ucd means:', np.array2string(np.nanmean(ref_u, axis=1), precision=2),
          '\n  ref_gmd means:', np.array2string(np.nanmean(ref_g, axis=1), precision=2))


if __name__ == '__main__':
    main()
