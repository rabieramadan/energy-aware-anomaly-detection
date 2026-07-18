# Results index — every figure & table traces to a CSV

| Paper item | File | Source CSV |
|------------|------|-----------|
| Fig. energy-blindness mechanism | figures/fig13_mechanism.png | results/energy_shape_2d.csv, energy_shape_2d_noisy.csv |
| Fig. hybrid repair | figures/fig8_hybrid.png | results/hybrid_ablation.csv, bootstrap_ci.csv |
| Fig. Paderborn real damage | figures/fig10_paderborn_severity.png | results/paderborn_results.csv |
| Fig. per-bearing real-damage table | figures/fig_real_damage_table.png | results/paderborn_results.csv |
| Fig. threshold robustness + bootstrap CIs | figures/fig14_threshold_robustness.png | results/threshold_sweep.csv, bootstrap_ci.csv |
| Fig. cross-operating-condition | figures/fig12_crosscond.png | results/paderborn_crosscond.csv |
| Fig. severity curve | figures/fig2_severity_curve.png | results/results_severity_main.csv, results_severity_classical.csv |
| Fig. detection latency | figures/fig3_latency.png | results/latency.csv, onset_crossover.csv |
| Fig. temporal comparison | figures/fig7_temporal.png | results/temporal_comparison.csv |
| Fig. MIMII native SNR | figures/fig9_mimii_native_snr.png | results/mimii_native_snr.csv (3 native SNRs) |
| Fig. hyperparameter sensitivity | figures/fig15_hparam.png | results/hparam_ablation.csv |
| Fig. operating-envelope map (incl. Deep SVDD) | figures/fig11_envelope_map.png | results/grand_summary.csv, deep_svdd_baseline.csv |
| Fig. confusion (CWRU/MIMII) | figures/fig5_confusion_cwru.png, fig6_confusion_mimii.png | results/summary_table.csv |
| Table: operating envelope | (paper Table I) | results/grand_summary.csv |
| Table: McNemar (Holm-Bonferroni) | (paper Table II) | results/mcnemar_corrected.csv |
| Table: computational cost | (paper Table III) | results/cost_table.csv |
| Multi-seed summary | — | results/multiseed_summary.csv |
| CWNN-AE baseline | — | results/cnnae_cwru.csv, cnnae_mimii.csv |
| GHMM ablation | — | results/ablation_ghmm.csv |
| Interference/gain crossover | — | results/crossover_interference.csv, crossover_gain.csv |
| Fig. family-wide energy-blindness (L1/L2/Linf) | figures/fig_family_blindness.png | reproduce/r09_family_normalizers.py -> family_experiment.json |
| Converse-control baselines (LOF, PCA-recon) | — | reproduce/r10_extra_baselines.py -> extra_baselines.json |
| Fig. energy x shape 2D map | figures/fig_2dmap.png | reproduce/r12_energy_shape_map.py -> exp_2dmap.json |
| Fig. invariance-sensitivity frontier | figures/fig_pareto.png | reproduce/r13_invariance_frontier.py -> exp_pareto.json |
| Fig. noise robustness | figures/fig_noise.png | reproduce/r14_noise_robustness.py -> exp_noise.json |
