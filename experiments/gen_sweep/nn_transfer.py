"""Does the frozen learned selector transfer to other (M, d, K)?

Loads the archived attention checkpoints (trained once at M=64, d=4, K=8 on 600
CDL-A channels) and applies them, without any retraining or refitting, to the
thresholds measured in the generalisation report.  The token features are the
same log-singular-value tokens used at training time; when K*d != 32 the frozen
model is structurally inapplicable and that is reported instead of silently
reshaped.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/tvt_cpu'))
sys.path.insert(0, str(ROOT / 'experiments/wcl_cpu'))


def tokens_from_lam(lam):
    """Reproduce benchmark.feature_tokens from squared singular values.

    lam has shape (n_channels, K, d); tokens are (n_channels, K*d, 3) with the
    per-user mean/scale taken over that user's d streams, exactly as at training.
    """
    lam = np.asarray(lam, float)
    n_ch, K, d = lam.shape
    logs = 0.5 * np.log(lam)
    sig2 = np.exp(2 * logs)
    tok = np.stack([logs, logs - logs.mean(-1, keepdims=True),
                    sig2 / sig2.sum(-1, keepdims=True)], -1)
    return tok.reshape(n_ch, K * d, 3).astype('float32')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', required=True)
    p.add_argument('--ckpt-dir', required=True)
    p.add_argument('--model-source', required=True)
    p.add_argument('--widths', default='32,128')
    p.add_argument('--out', required=True)
    a = p.parse_args()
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
        ck[w] = dict(predictor=Predictor(model, c['mu'], c['sd'], c['target_mean'], c['target_std']).eval(),
                     meta={k: (v.tolist() if hasattr(v, 'tolist') else v)
                           for k, v in c.items() if k in ('width', 'heads', 'num_users', 'd', 'token_dim')})
    rep = json.loads(Path(a.report).read_text())
    out = {'checkpoints': {str(w): v['meta'] for w, v in ck.items()}, 'runs': {}}
    torch.set_num_threads(1)
    for run in rep['runs']:
        key = f"{run['bits']}:{run['d']}:{run['K']}"
        lam = np.asarray(run['lam'], float)
        entry = {'M': run['M'], 'd': run['d'], 'K': run['K'], 'n_channels': len(lam), 'predictors': {}}
        for br in ('gmd', 'ucd'):
            entry['reference_' + br] = dict(mean_db=run['reference'][br]['mean_db'])
        n_tokens = int(np.prod(lam.shape[1:]))
        if n_tokens != 32:
            entry['status'] = ('structurally inapplicable: frozen model expects K*d=32 tokens, '
                               f'this configuration has {n_tokens}')
            out['runs'][key] = entry
            continue
        X = tokens_from_lam(lam)
        with torch.inference_mode():
            for w, c in ck.items():
                pred = c['predictor'](torch.from_numpy(X)).numpy().ravel()
                rec = {'pred': pred.tolist()}
                for br in ('gmd', 'ucd'):
                    ref = np.asarray(run['reference'][br]['tau'], float)
                    ok = np.isfinite(ref) & np.isfinite(pred)
                    e = pred[ok] - ref[ok]
                    rec[br] = dict(n=int(ok.sum()), mae_db=float(np.abs(e).mean()),
                                   bias_db=float(e.mean()), max_db=float(np.abs(e).max()),
                                   rmse_db=float(np.sqrt(np.mean(e ** 2))),
                                   pred_mean_db=float(pred[ok].mean()), ref_mean_db=float(ref[ok].mean()))
                entry['predictors'][f'attention{w}_frozen'] = rec
        entry['status'] = 'applied frozen (trained at M=64,d=4,K=8)'
        out['runs'][key] = entry
        print(key, entry['status'])
        for nm, rec in entry['predictors'].items():
            print('   ', nm, {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in rec.items() if k != 'pred'})
    Path(a.out).write_text(json.dumps(out, indent=2))
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
