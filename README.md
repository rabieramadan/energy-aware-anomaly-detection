# Energy-Aware Ensemble-Histogram Anomaly Detection

Reproducibility package for the paper:

> **Energy-Aware Ensemble-Histogram Anomaly Detection: Diagnosing and Repairing
> an Energy Blind Spot and Mapping the Operating Envelope of a Semi-Supervised
> Machine-Fault Detector.**

This study reimplements and extends the semi-supervised ensemble-feature
Gaussian-HMM detector of **Park et al., "Anomaly Detection for Small Gas Pipeline
Leaks Using an Acoustic Emission Sensor," _IEEE Access_ vol. 13, 2025**
(DOI [10.1109/ACCESS.2025.3648738](https://doi.org/10.1109/ACCESS.2025.3648738)),
and evaluates it on three public, train-on-normal benchmarks.

The manuscript (`paper/main.pdf`, `paper/main.tex`) and every result table
(`results/*.csv`) and figure (`figures/*.png`) are included. All numbers in the
paper trace to a saved CSV.

---

## Headline result (runs in ~1 minute, no download)

```bash
pip install -r requirements.txt
python scripts/run_demo.py
```

This reproduces the paper's mechanism finding on a controlled synthetic example:

| method   | pure-energy fault | pure-shape fault |
|----------|-------------------|------------------|
| Proposed | ~0.50 (blind)     | ~1.00            |
| Hybrid   | ~1.00 (repaired)  | ~1.00            |

The original method's ROC-AUC is **exactly chance** on a fault that changes only
signal energy, because it L1-normalizes each spectral histogram (it is a pure
*shape* detector). The hybrid variant restores an energy channel and repairs the
blind spot.

### Family-level extension (new analysis)

The blind spot is not specific to the L1 front end: it is a structural property
of the whole *amplitude-normalized spectral-histogram family*. Three additional
drivers demonstrate this and are picked up automatically by `reproduce_all.py`:

```bash
python reproduce/r09_family_normalizers.py   # L1 / L2 / Linf + un-normalized channel
python reproduce/r10_extra_baselines.py      # LOF and PCA-reconstruction converse controls
python reproduce/r11_family_figure.py        # renders fig_family_blindness.png
python reproduce/r12_energy_shape_map.py     # energy x shape 2D transition map (paper Fig. 5)
python reproduce/r13_invariance_frontier.py  # tunable invariance-sensitivity frontier (paper Fig. 6)
python reproduce/r14_noise_robustness.py     # noise robustness of blindness + repair (paper Fig. 7)
```

Under an exact pure-energy contrast, **every** 1-homogeneous normalizer (L1, L2,
Linf) scores ROC-AUC 0.500, independent of the downstream classifier, while an
un-normalized log-band-energy channel scores 1.000 — the empirical form of the
paper's Corollary 1. These experiments are self-contained (they synthesize their
own signals) and each self-checks against the reported values. Three further drivers (`r12`-`r14`) map the blind spot across the joint energy-shape fault plane, trace the tunable invariance-sensitivity frontier of the energy-tolerance dead-zone, and confirm the repair is robust down to -6 dB SNR at no cost on shape-carrying faults.

---

## Reproduce every headline result (one command)

The repo ships the preprocessed **seqbanks** (`data/seqbanks/*.npz`, ~230 MB) so
you can regenerate every table without the multi-hour raw download + extraction:

```bash
pip install -r requirements.txt
python reproduce/reproduce_all.py
```

This runs six drivers, each re-computing a result CSV into `results_repro/` and
self-checking it against the published value. Expected wall time ~10–15 min on a
laptop CPU. Each driver prints `[OK ]`/`[XX ]` lines, e.g.:

```
>>> r03_mimii_repair.py
   [OK ] Proposed AUC (blind):   got 0.541  (paper 0.541)
   [OK ] Hybrid AUC (repaired):  got 0.908  (paper 0.908)
```

| Driver | Reproduces | Paper figure/table |
|--------|-----------|--------------------|
| `r01_cwru_severity.py`      | severity × SNR AUC       | Fig. 2, `results_severity_main.csv` |
| `r02_paderborn.py`          | real-damage per-bearing F1| Fig. 10, `paderborn_results.csv` |
| `r03_mimii_repair.py`       | energy blindness + repair | `mimii_results.csv` |
| `r04_mechanism.py`          | energy/shape law (AUC=0.50)| Fig. 13, `energy_shape_2d.csv` |
| `r05_threshold_bootstrap.py`| threshold sweep + bootstrap CIs | Fig. 14, `threshold_sweep.csv`, `bootstrap_ci.csv` |
| `r06_crosscond.py`          | cross-operating-condition | Fig. 12, `paderborn_crosscond.csv` |
| `r07_invariance.py`         | Propositions 1 & 2 (gain invariance, pure-energy AUC = 0.5) | Section III (Mathematical Model) |
| `r08_deep_svdd.py`          | Deep SVDD baseline row (Ruff et al. 2018) | Fig. 11 / Table I, `deep_svdd_baseline.csv` |

Run a subset by prefix: `python reproduce/reproduce_all.py r02 r03`.

`r08_deep_svdd.py` needs PyTorch and is therefore skipped by the default
`reproduce_all.py` sweep. To run it, install torch (`pip install torch
--index-url https://download.pytorch.org/whl/cpu`) and call it directly:
`python reproduce/r08_deep_svdd.py` (or `reproduce_all.py r08`). It reproduces
the Deep SVDD envelope row: CWRU 0.703, MIMII 0.995, Paderborn 0.839 AUC / 0.745 F1.

To rebuild the seqbanks from raw data instead of using the shipped ones:
`python scripts/download_*.py` then `python scripts/build_seqbanks.py --dataset cwru`.

## Repository layout

```
src/                Core code (self-contained, no absolute paths)
  pipeline.py       EnsembleFeatureExtractor, GHMMDetector, ProposedModel,
                    HybridProposed  (the method + its energy-aware repair)
  baselines.py      TFOCSVM, TFIsolationForest, CNNAutoencoder, CUSUMDetector
  experiment.py     RMS-normalization, noise injection, thresholding, metrics
reproduce/          One driver per result + reproduce_all.py orchestrator
scripts/
  run_demo.py            No-download headline demo (above)
  build_seqbanks.py      Raw .mat/.wav -> data/seqbanks/*.npz
  download_cwru.py       CWRU drive-end subset (GitHub mirror)
  download_mimii.py      MIMII valve/id_00 (Zenodo range-requests, no full ZIP)
  download_paderborn.py  Paderborn RAR archives + extraction
data/seqbanks/      Shipped preprocessed sequences (reproduce without downloading)
results/            27 result CSVs (every table in the paper)
results_repro/      Written by the reproduce/ drivers (created on first run)
figures/            16 figure PNGs
configs/            Experiment configs + validated reference list
paper/              main.tex + compiled main.pdf (IEEE Access format)
```

## Datasets (all public; none redistributed here)

| Dataset | Modality | What it tests | Source |
|---------|----------|---------------|--------|
| **CWRU** | 12 kHz vibration | synthetic severity + SNR axis | GitHub mirror `s-whynot/CWRU-dataset` |
| **MIMII** valve id_00 | 16 kHz acoustic | real factory noise; energy-cue fault | Zenodo record `3384388` (DOI 10.5281/zenodo.3384388) |
| **Paderborn** | 64 kHz vibration | **real** accelerated-lifetime damage, 4 operating conditions | KAt DataCenter `groups.uni-paderborn.de/kat/BearingDataCenter/<CODE>.rar` |

Download example:

```bash
python scripts/download_cwru.py       --out data/cwru
python scripts/download_mimii.py --snr 6 --machine valve --id id_00 \
       --n-normal 140 --n-abnormal 119 --out data/mimii
python scripts/download_paderborn.py  --out data/paderborn   # needs bsdtar/unrar
```

The seven Paderborn damaged bearings used (KI04/KI18/KI16 inner, KA22/KA16 outer,
KB23/KB24 combined) all carry **real** fatigue-pitting damage — no artificial
EDM/drilled defects — verified against the dataset catalogue (Lessmeier et al.,
2016).

## Method in one paragraph

Each signal segment → DFT amplitude spectrum → an ensemble of `D` randomly
frequency-clipped, re-binned, **L1-normalized** histograms; a bootstrap OC-SVM
per submodule turns each histogram into a signed distance-to-boundary; the
`D`-dim per-segment embedding sequence is scored by a 2-state Gaussian HMM
(trained Baum–Welch on normal only). The **hybrid** appends a non-normalized
log-band-energy vector to the embedding before the GHMM, restoring the energy
sensitivity the L1 step removes.

## Key findings reproduced

1. **Energy blindness (mechanism).** Proposed AUC = 0.50 for any pure-energy
   change; responds only to spectral shape. `results/energy_shape_2d.csv`,
   `figures/fig13_mechanism.png`.
2. **Repair.** MIMII valve AUC 0.53 → 0.91 (non-overlapping bootstrap CIs),
   trading some gain-invariance. `results/bootstrap_ci.csv`, `figures/fig8_hybrid.png`.
3. **Real damage, with rigor.** Paderborn F1 0.967/0.989 (Proposed/Hybrid) vs
   0.822 (OC-SVM) / 0.667 (IsoForest); Holm–Bonferroni-corrected McNemar,
   threshold-robust, condition-robust. `results/paderborn_results.csv`,
   `results/mcnemar_corrected.csv`, `results/threshold_sweep.csv`,
   `results/paderborn_crosscond.csv`.
4. **Fair temporal comparison.** Learned GHMM does not beat a parameter-free
   CUSUM on stationary faults. `results/temporal_comparison.csv`.
5. **Operating-envelope map + cost.** `results/grand_summary.csv`,
   `results/cost_table.csv`, `figures/fig11_envelope_map.png`.

## Notes / gotchas

- On some conda builds, set the OpenMP guard before importing numpy/sklearn
  (the demo does this automatically):
  `OMP_NUM_THREADS=1 KMP_AFFINITY=disabled MKL_NUM_THREADS=1`.
- MIMII per-machine ZIPs are 7–11 GB. `download_mimii.py` uses HTTP range
  requests to fetch individual WAVs without downloading the whole archive.
- torch (for the CNN/LSTM autoencoder baselines) is optional; install the CPU
  wheel separately (see `requirements.txt`).

## Citation

If you use this code, please cite the original Park et al. (2025) paper and this
extension. Reference list with resolvable DOIs: `configs/references_validated.json`.

## License

Code released for research reproducibility. Datasets remain under their
respective original licenses; download them from the official sources above.
