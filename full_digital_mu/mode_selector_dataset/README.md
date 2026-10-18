# Full-digital SVD/CBD/UCD selector dataset

This package generates one directly trainable sample for every complete
strict-BD channel realization and SNR point. It does not emit pair-level or
user-level surrogate datasets.

## Model input

Each split stores `x_log10_post_bd_snr` with shape `[N,K,d]`:

```text
x[n,k,i] = log10((10^(snr_db/10)/(K*d)) * sigma_BD[n,k,i]^2)
```

The user axis is sorted by descending total effective power. The stream axis
is sorted by descending singular value. This retains every effective
subchannel needed by SVD, strongest-weakest CBD pairing, and per-user UCD.

## Targets

Each `<split>.npz` contains:

- `mode_rates [N,3]`: full-system sum GMI in `[SVD,CBD,UCD]` order.
- `mode_rate_sem [N,3]`: Monte Carlo standard error.
- `optimal_mode [N]`: `argmax(mode_rates)`.
- `snr_db`, `channel_index`, and `channel_seed` for grouping and auditing.

Every SNR point from one physical channel remains in one split. The output
directory also contains `metadata.json` with dimensions, definitions, per-SNR
counts, class counts, and complexity proxies.

## Formal generation

The default command generates 1000/200/300 independent train/validation/test
channels at each of nine SNR points:

```powershell
python -m full_digital_mu.mode_selector_dataset.generate `
  --channel-type cdl-a `
  --num-users 8 --num-tx-antennas 128 --num-rx-antennas 4 `
  --num-streams-per-user 4 --bits-per-symbol 6 `
  --snr-values-db 5 10 15 17.5 20 22.5 25 27.5 30 `
  --train-channels 1000 --validation-channels 200 --test-channels 300 `
  --label-num-samples 128 --label-repeats 2 --label-batch-channels 8 `
  --device cuda `
  --output-dir full_digital_mu/mode_selector_dataset/datasets/formal
```

This produces 1000/200/300 samples per SNR and 13,500 samples in total.

## Training

The selector uses a shared per-user encoder with permutation-invariant mean/max
pooling. It regresses `CBD-SVD` and `UCD-SVD` GMI gains and chooses the largest
relative rate:

```powershell
python -m full_digital_mu.mode_selector_dataset.train `
  --dataset-dir full_digital_mu/mode_selector_dataset/datasets/formal `
  --output-dir full_digital_mu/mode_selector_dataset/datasets/formal/selector_model `
  --device cuda
```

The output directory contains `best_selector.pt`, `history.csv`, and
`metrics.json`. Selection quality is reported as both hard-label accuracy and
mean GMI regret relative to the per-sample oracle.

## Power refinement

After the selector chooses one of SVD/CBD/UCD, a unified mirror-ascent pass can
refine only the per-user stream energies:

```powershell
python -m full_digital_mu.mode_selector_dataset.power_refinement `
  --dataset-dir full_digital_mu/mode_selector_dataset/datasets/formal `
  --split test --mode-source selector --batch-size 30 `
  --opt-samples 64 --eval-samples 128 `
  --iterations 4 --step-size 0.25 --min-accept-gain 0.02 `
  --device cuda `
  --output-dir full_digital_mu/mode_selector_dataset/datasets/formal/power_refinement_attention_full_dual_opt64_min002
```

The optimizer keeps the selected decomposition directions fixed and updates
`q[k,i] >= 0, sum_i q[k,i] = d` by exponentiated-gradient mirror ascent.  By
default, a candidate update must improve both the gradient sample bank and a
second fixed acceptance sample bank, which reduces Monte Carlo overfitting in
the high-SNR saturated region.  UCD uses the same noise-normalized output-SNR
construction as the label generator rather than the ideal equal-SNR formula.
