# Joint MU-THP-MART prototype

This folder contains an independent full-digital multi-user algorithm prototype.
It does not reuse the hybrid paper's Adam/Soft-AO loop.

The design is:

1. dominant left receive subspaces per user;
2. greedy user ordering scored by scalar finite-alphabet BICM-GMI;
3. regularized right preconditioning followed by RQ triangularization;
4. joint Tomlinson-Harashima precoding over all users and streams;
5. discrete finite-alphabet power loading using scalar GMI marginal gains.

The implementation avoids joint `M^(K*d)` constellation enumeration. The exact
reporting path uses the existing modulo-aware BICM-GMI and BER metrics.

Run the experiment from the repository root with:

```powershell
python -m full_digital_mu.mu_thp_mart.run_experiment --channel-type rayleigh --num-channels 4 --snr-start-db 0 --snr-stop-db 20 --snr-step-db 5 --selection-num-samples 64 --report-num-samples 256
```

For a paper-scale configuration, use the same `K`, `Nt`, `Nr`, `d`, labeling,
channel seeds, and Monte Carlo batches as the hybrid experiments. The default
script settings are intentionally small for a fast smoke test.

The final candidate selector evaluates BD-SVD and MU-THP on a small selection
batch. Reported values use a disjoint batch, so the selection curve is not an
oracle chosen on the reporting samples. THP also receives a fixed design-side
normalization for its actual post-modulo average transmit power.
