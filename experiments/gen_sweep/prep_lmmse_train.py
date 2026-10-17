"""Build the LMMSE(tracking)-labelled attention training set from the archived sweep.

Labels: interpolated UCD-SVD crossings of the tracking-mode payload rates.
Inputs : per-channel spectral tokens of the *estimated* channel at the SNR closest
         to that channel's crossing (the runtime operating point).
Splits reuse the archived 600/200/200 train/validation/test indices.
"""
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[2] / 'paper/wcl/data/final_results.npz'
OUT = 'results/lmmse_train.npz'
MODE = 2  # tracking (pilot SNR = data SNR)


def crossing(snrs, y):
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if not len(c):
        return np.nan
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j]))


def tokens_at(logs_at_sel, n):
    logs = np.asarray(logs_at_sel, float).reshape(n, 8, 4)
    sig2 = np.exp(2 * logs)
    return np.stack([logs, logs - logs.mean(-1, keepdims=True),
                     sig2 / sig2.sum(-1, keepdims=True)], -1).reshape(n, 32, 3).astype('float32')


def build(indices):
    z = np.load(DATA)
    snrs = np.asarray(z['snrs'], float)
    methods = [str(x) for x in z['methods']]
    i_svd, i_ucd = (methods.index('svd'), methods.index('ucd'))
    rate = z['rate'][MODE][indices]
    logs_all = z['features'][MODE][indices, :, :32]
    ys = np.array([crossing(snrs, rate[i, :, i_ucd] - rate[i, :, i_svd]) for i in range(len(indices))])
    keep = np.isfinite(ys)
    sel = np.where(np.abs(snrs[None, :] - ys[:, None]).argmin(axis=1))
    X = tokens_at(logs_all[keep, sel[0][keep]], int(keep.sum()))
    return X, ys[keep]


def main():
    z = np.load(DATA)
    tr = z['train_indices'].tolist(); va = z['validation_indices'].tolist(); te = z['test_indices'].tolist()
    Xtr, ytr = build(tr); Xva, yva = build(va); Xte, yte = build(te)
    np.savez_compressed(OUT, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                        label_note='tracking-mode UCD-SVD crossing (LMMSE pilot SNR = data SNR)',
                        input_note='tokens of the LMMSE-estimated spectrum at the crossing-nearest SNR')
    print(f'Xtr {Xtr.shape} ytr {ytr.shape} | ytr mean {ytr.mean():.3f} std {ytr.std():.3f} '
          f'| yva {yva.mean():.3f} | yte {yte.mean():.3f}')
    print('WROTE', OUT)


if __name__ == '__main__':
    main()
