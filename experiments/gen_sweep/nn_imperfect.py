"""Frozen attention experts under LMMSE imperfect CSI.

Applies the checkpoints trained once on perfect-CSI labels to the estimated
spectrum of the fixed and tracking modes.  Two input variants:
  (a) 'at_crossing': tokens of the estimate at the SNR closest to the channel's
      simulated crossing (runtime-realistic operating point),
  (b) 'at_snr0'    : tokens at 5 dB (the exact input the archived benchmark used).
Compares against the same interpolated crossings used for the analytic predictor.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
try:
    ROOT = Path(__file__).resolve().parents[2]
except IndexError:
    ROOT = Path('/work/wcl')
sys.path.insert(0, str(ROOT / 'experiments/tvt_cpu'))
sys.path.insert(0, str(ROOT / 'experiments/wcl_cpu'))


def tokens_from_logs(logs):
    """benchmark.feature_tokens on a (n,K,d) log-sigma array. logs here: (n,32)."""
    logs = np.asarray(logs, float).reshape(len(logs), 8, 4)
    sig2 = np.exp(2 * logs)
    return np.stack([logs, logs - logs.mean(-1, keepdims=True),
                     sig2 / sig2.sum(-1, keepdims=True)], -1).reshape(len(logs), 32, 3).astype('float32')


def stats(pred, ref):
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    ok = np.isfinite(p) & np.isfinite(r)
    if ok.sum() == 0:
        return dict(n=0)
    e = p[ok] - r[ok]
    return dict(n=int(ok.sum()), mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                std_db=float(e.std()), max_db=float(np.abs(e).max()),
                pred_mean_db=float(p[ok].mean()), ref_mean_db=float(r[ok].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--ckpt-dir', required=True)
    ap.add_argument('--model-source', required=True)
    ap.add_argument('--widths', default='32,128')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    from benchmark import original_class, Predictor
    cls = original_class(a.model_source)
    ck = {}
    for w in (int(x) for x in a.widths.split(',')):
        path = Path(a.ckpt_dir) / f'attention_{w}.pt'
        if not path.exists():
            continue
        c = torch.load(path, map_location='cpu')
        model = cls(c['num_users'], c['d'], c['token_dim'], c['width'], c['heads'], 0.1)
        model.load_state_dict(c['model_state_dict']); model.eval()
        ck[w] = Predictor(model, c['mu'], c['sd'], c['target_mean'], c['target_std']).eval()
    torch.set_num_threads(1)
    z = np.load(a.input)
    snrs = z['snrs']; modes = ['perfect', 'fixed', 'tracking']
    out = {'modes': modes, 'variants': [], 'per_mode': {}}
    for variant in ('at_crossing', 'at_snr0'):
        out['variants'].append(variant)
    for mi, mode in enumerate(modes):
        logs = z['logs'][mi]                                   # (n,13,32)
        ref_u, ref_g = z['ref_ucd'][mi], z['ref_gmd'][mi]
        entry = {'mode': mode, 'reference_ucd_db': float(np.nanmean(ref_u)),
                 'reference_gmd_db': float(np.nanmean(ref_g)), 'per_variant': {}}
        for variant in ('at_crossing', 'at_snr0'):
            sel = (np.abs(snrs[None, :] - ref_u[:, None]).argmin(axis=1)
                   if variant == 'at_crossing' else np.zeros(len(logs), dtype=int))
            X = tokens_from_logs(np.array([logs[i, sel[i]] for i in range(len(logs))]))
            entry['per_variant'][variant] = {'preds': {}}
            for w, model in ck.items():
                with torch.inference_mode():
                    pr = model(torch.from_numpy(X)).numpy().ravel()
                entry['per_variant'][variant]['preds'][str(w)] = {
                    'ucd': stats(pr, ref_u), 'gmd': stats(pr, ref_g), 'pred': pr.tolist(),
                    'pred_mean_db': float(pr.mean())}
            st = entry['per_variant'][variant]['preds']['32']['ucd']
            print(f'[{mode}/{variant}] ucd MAE={st["mae_db"]:.3f} bias={st["bias_db"]:+.3f} '
                  f'pred={st["pred_mean_db"]:.2f} ref={np.nanmean(ref_u):.2f}')
        out['per_mode'][mode] = entry
    Path(a.out).write_text(json.dumps(out, indent=2))
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
