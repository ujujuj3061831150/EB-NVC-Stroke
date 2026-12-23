# Empirical-Bayes Neurovascular Coupling Inversion & EEG Timing Biomarkers in Stroke (N = 84)

Reference implementation and reproducible evaluation pipeline for:
**"Limits of Empirical-Bayes Neurovascular Coupling Inversion and EEG Timing Biomarkers Across Hemorrhagic and Ischemic Stroke Cohorts"**

## Repository Structure

```text
.
├── data_hefmi.py                  # HEFMI-ICH (n=37) loader & split-isolated EEG/fNIRS conditioning
├── models/
│   ├── __init__.py
│   └── physio_nvc_ssm.py          # Mode-exact 5-basis Gamma HRF bank, graph modulator & EB-NVC-Net
├── train_eval_route_a.py          # Stage 1: 37-fold blind LOSO PyTorch training -> predictions & biomarkers
├── finalize_route_a.py            # Stage 2: HEFMI-ICH reliability ceilings, 8-trial EB-NVC, screening & ICH FDR
├── eval_cross_stroke_84.py        # Stage 3: External Liu2024 (n=47) pure-EEG timing & acute IS FDR audit
├── build_mep_figures.py           # Unified-palette vector figure generator (Figs. 2-4)
└── results/
    ├── route_a_metrics.json       # Complete quantitative results & 95% CIs
    ├── fold_manifest.json         # Deterministic split indices for reproducibility
    ├── subject_nvc_biomarkers.csv # Subject-level HEFMI-ICH (n=37) NVC & EEG descriptors
    ├── clinical_ich_fdr.csv       # Partial Spearman & BH-FDR clinical associations (ICH n=20 / n=19)
    ├── liu2024_nvc_biomarkers.csv # Subject-level Liu2024 (n=47) pure-EEG envelope latency & laterality
    └── figures/
        └── mep/                   # Final vector figures (Fig. 1 HTML/PDF + unified Figs. 2-4 PDFs)
```

## Public Datasets

Both datasets analyzed in this study are publicly archived and de-identified by the original authors:
- **HEFMI-ICH ($n = 37$: 17 HC, 20 ICH)**: Shi et al., *Scientific Data* 12:1816 (2025), DOI: [`10.1038/s41597-025-06100-7`](https://doi.org/10.1038/s41597-025-06100-7).
- **Liu2024 Acute Ischemic Stroke ($n = 47$ unique patients)**: Liu et al., *Scientific Data* 11:131 (2024), DOI: [`10.1038/s41597-023-02787-8`](https://doi.org/10.1038/s41597-023-02787-8); duplicate records (`sub-5`, `sub-15`, `sub-49`) excluded *a priori* per NEMAR notice `nm000158`.

## Four Evaluation Branches & Anti-Leakage Guarantees

1. **Mode-Exact Five-Basis Gamma HRF Bank (`models/physio_nvc_ssm.py`)**:
   - Five causal Gamma kernels on a 70-sample grid ($f_s = 10\,\mathrm{Hz}$, $t_s = s/f_s$ for $s = 0,\dots,69$) with exact continuous peak modes $\tau_k \in \{2.00, 3.25, 4.50, 5.75, 7.00\}\,\mathrm{s}$ and constant dispersion $\sigma_{\mathrm{HRF}} = 1.1\,\mathrm{s}$ ($b_k = \frac{-\tau_k + \sqrt{\tau_k^2 + 4\sigma_{\mathrm{HRF}}^2}}{2}$, $a_k = 1 + \frac{\tau_k}{b_k}$).
2. **Split-Isolated Conditioning (`data_hefmi.py`, `finalize_route_a.py`, `eval_cross_stroke_84.py`)**:
   - Per-trial $0\text{--}1\,\mathrm{s}$ optical baseline subtraction suppresses pre-trial tail carryover on `HEFMI-ICH`.
   - Bad-channel repair ($> 5\times$ training-fold median SD), MAD standardization with $[-8, 8]$ clipping, top-quartile channel ranking, analytical priors, and logistic/Youden thresholds are estimated strictly within each training or calibration split $\mathcal{I}_{\mathrm{tr}}$ and applied frozen to held-out $\mathcal{I}_{\mathrm{te}}$.
3. **Key Audited Findings**:
   - **Closed-Form NVC Screening (Outer 37-Fold LOSO)**: ICH $\hat{R}_{\mathrm{amp}}$ drops 46% ($p = 1.31 \times 10^{-4}$); closed-form population priors achieve point $\mathrm{AUC} = 0.824$ (Acc $81.1\%$, Sens $70.0\%$, Spec $94.1\%$) vs. Combined NVC ($0.685$), HbO-only ($0.674$), and EEG-only ($0.579$).
   - **Reliability Bounds & 8-Trial Damped EB-NVC**: Against a chronological 8-vs-22 $\Delta\mathrm{HbO}$ ceiling of $+0.0420$, 8-trial damped EB-NVC reaches $+0.0394$ all-90 signed $r$ ($p = 0.0127$ vs. Canonical-HRF $+0.0199$) and lowers top-quartile RMSE to $0.668\,\mu\mathrm{M}$ ($p = 0.0173$ vs. Canonical; $p = 5.40 \times 10^{-9}$ vs. Local Multi-Basis Ridge) while preserving waveform morphology ($|r| = 0.6383$).
   - **Cross-Cohort Clinical Timing Biomarkers (Separate BH-FDR Families)**: Blind ICH basis-shift asymmetry $\Delta\tau_{\mathrm{ipsi-contra}}$ tracks mRS ($\rho_{\mathrm{adj}} = +0.650, q_{\mathrm{part}} = 0.0210$) and MBI ($\rho_{\mathrm{adj}} = -0.754, q_{\mathrm{part}} = 0.0036$; 12-test family) where single-channel optical peak latency ($p = 0.784$) and pure-EEG controls are null. In acute IS (`Liu2024`, $n=47$), ipsilesional EEG peak latency $t_{\mathrm{pk,ipsi}}$ independently tracks mRS ($\rho_{\mathrm{adj}} = -0.457, q_{\mathrm{part}} = 0.0165$; 9-test pure-EEG family).

## Reproduction Commands

> Note: Running Stage 1 generates `results/route_a_predictions.npz` (~188 MB, excluded from git via `.gitignore`).

```bash
# Stage 1: 37-fold blind LOSO training & OOF predictions
python train_eval_route_a.py

# Stage 2: HEFMI-ICH reliability ceilings, 8-trial EB-NVC, screening & ICH BH-FDR audit
python finalize_route_a.py

# Stage 3: External Liu2024 (n=47) pure-EEG timing & acute IS BH-FDR audit
python eval_cross_stroke_84.py

# Regenerate unified-palette manuscript figures (Figs. 2-4 -> results/figures/mep/)
python build_mep_figures.py
```
