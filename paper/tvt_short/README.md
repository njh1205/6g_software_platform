# TVT short-paper package

## Main claim
The paper compares three different threshold-selection costs, not just an AI model against an intentionally slow baseline:

1. **Receiver-faithful bisection:** each midpoint evaluates the actual cached SVD/UCD-THP BICM receiver with paired symbols/noise. This is the deployment-relevant expensive baseline.
2. **Analytical proxy bisection:** a Yang-style nearest-neighbour/THP-power approximation using only reduced-channel singular values. This is cheap and must be included; the neural model is not claimed to beat it in latency.
3. **One-pass spectral expert:** cached attention model on the same reduced-channel tokens.

The Xeon result is: receiver bisection at 0.1-dB tolerance takes 7.38 s/channel; width-32 attention takes 0.163 ms/channel (2.20e3 speedup after common RF/BD preprocessing). The analytical proxy takes 0.136 ms but has 0.372-dB MAE, versus 0.079 dB for width 32.

## Important scope
- The 1000-channel payload experiment and the selector labels use the existing `paper/wcl/data/final_results.npz`.
- The complexity benchmark is perfect CSI, because the online feature input must be defined before comparing tracking-CSI latency. It uses 24 independent test channels for complete receiver-search timing and 8 independent high-MC channels for tolerance error.
- AI training is offline; model-loading and offline training are excluded from online latency and reported separately.
- The receiver bisection caches RF/BD/whitening/SVD preprocessing. It is not deliberately slowed by rebuilding common factors at every midpoint.
- `proxy_bisection` is a formula comparator, not a receiver-equivalent capacity claim.

## Build
```
cd paper/tvt_short
export PATH=/Users/ning/texlive/2025/bin/universal-darwin:$PATH
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The PDF is `main.pdf`; generated values are in `numbers.tex`, `benchmark_table.tex`, and `data/`/`experiments/tvt_cpu/results/`.

## Proof supplement
`proof_note.tex` / `proof_note.pdf` contains the full derivation supporting the short paper:

1. exact RF--BD power-preserving reduction;
2. augmented-channel determinant/output-SINR product identity;
3. derivation of the Yang two-stream curvature constant
   `t0 = 1 + W(e^{-1}) = 1.2784645`, `t0^2 = 1.6344716`;
4. nearest-neighbour BICM/modulo Q proxy and the `L/(L-1)` boundary factor;
5. analytical-root transfer theorem
   `|tau_tilde - tau| <= E_R/c`;
6. bisection tolerance bound and residual-predictor corollary.

The proof explicitly says that the output-SINR identity transfers the reference
algebra to the whitened RF--BD channel, but does not turn the implemented
finite-SNR data-domain UCD-THP rate into an exact scalar-SINR function. The
finite-SNR receiver mismatch appears as `E_R` in the root-transfer theorem.
