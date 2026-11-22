# memory-readout-bench

Can a memory be read from a static wiring diagram? This repository builds an open, fully controlled benchmark for that question using a simplified fly mushroom body. I simulate dopamine-gated learning, degrade the resulting synaptic weights the way electron microscopy would, and measure how many memories a decoder can still recover. The goal is a map of which memory loads and measurement qualities make memory decoding possible in principle.

## Question

Given only a static connectome (wiring + synapse sizes), when can we recover what an animal learned — and how does that depend on the plasticity rule, the number of stored memories, and the quality of the EM measurement?

## Approach

**Current model (Figures 10 onward).** Real hemibrain PN→KC wiring (113 PNs, 1,750 KCs, degree-normalized input, k-winners-take-all coding with f = 0.05), glomerular odors, and real KC→MBON connectivity grouped into 36 MBON-type output channels with synapse counts as starting weights (W0). Each trained odor is assigned one channel and multiplies the weights of its active KCs in that channel by (1 − eta). Decoders score candidate odors against distractors with conditioned AUC over 50 seeds. The paragraphs below describe the first, simpler model used for Figures 1 to 9.

**Circuit.** Projection neurons (`N_PN = 50`) send a binary random projection `J` to Kenyon cells (`N_KC = 2000`), with exactly `c = 6` PN inputs per KC. An odor is a nonnegative random vector over PNs; KC activity is top-`f` k-winners-take-all (`f = 0.05`), a stand-in for APL feedback. Two MBONs (approach, avoid) read out KC activity via weights `W` initialized to 1; valence is `W[avoid]·k − W[approach]·k`. Figures 7–9 replace J with real hemibrain wiring (113 PNs, 1,750 KCs, variable in-degree; see below).

**Learning rule.** Dopamine-gated three-factor depression: when an odor is paired with punishment, active KC→approach weights are multiplied by `(1 − η)` (`η = 0.8`); reward depresses the avoid compartment instead. `K` random odors are trained with random valence; additional unconditioned distractors serve as negatives.

**Decoder.** The candidate-odor decoder is given `J`, trained `W`, and a list of candidate odors. It re-encodes each odor, scores the max drop in MBON drive versus naive weights of 1 across compartments, and predicts valence from which compartment dropped more. Metrics are conditioned ROC-AUC and valence accuracy.

**Measurement model.** Observable EM weights are produced by `degrade`: multiplicative log-normal size-to-weight noise (`sigma`), a lower floor on observable weight, and random synapse dropout (missed synapses replaced by naive 1.0). Conditions are applied one at a time to the true `W`. Figure 6 adds a binary-state model (degrade_binary): depressed synapses read as one size state and naive synapses as another (size ratio 0.224), plus lognormal noise and optional missed synapses.

## Results

### Current headline (Figures 14 to 17)
- With exact starting weights, a decoder built from the generative model of learning (each memory weakens every active Kenyon-cell connection in one output channel by the same factor) reads memories almost perfectly: mean AUC 0.999 at 80 memories and 0.979 at 640 (with per-cell firing rates), against 0.735 for the binomial-tail decoder and 0.574 for the fractional-drop decoder at 640 (eta = 0.8). Most of the gain comes from the constraint that a learned odor must have every one of its connections in its channel weakened.
- Without any starting weights, the same decoder with a fitted model of the spread of starting weights and per-cell firing rates is about as good as the binomial decoder given the exact starting weights: 0.931 vs 0.935 at 80 memories under typical microscope noise. With strong depression (eta = 0.95) the missing baseline is nearly free (0.990 on noise-free labels); with weak depression (eta = 0.6) it still costs (0.886).
- Earlier rankings of the simple decoders depend on the assumed depression strength (Figure 14); the model-based decoder with a known baseline does not.
- Real starting weights are not lognormal (median KS statistic 0.174 across 36 channels), so a reference animal's lognormal parameters do not help over a self-fitted spread. The decoder's estimate of the depression factor itself is unreliable even when memory detection is excellent.
- One odor-dopamine pairing depresses the best-studied of these synapses (KC to MBON-γ1pedc) by about 90% in a living fly (Hige et al. 2015) and about 55% in an isolated brain (Yamada, Davidson & Hige 2024), so eta is roughly 0.55 to 0.9. In the isolated brain the depression is presynaptic (the paired-pulse ratio rises), so it may not fully change synapse sizes seen in EM. Figure 17 varies the fraction v of the depression that is structurally visible. With exact sizes and known starting weights any visible change suffices, but with realistic noise and no starting weights the model-based decoder scores 0.829 at full visibility and 0.602 at half (eta 0.6, the weak end of the measured range; 160 memories). Readability then depends mainly on how much of the depression is structural, which has not been measured.
- All of this is in simulation: each memory weakens one channel, learning is noise-free, and the structural visibility of depression is unknown. See Known limitations.

The key findings below come from the earlier, simpler model (Figures 1 to 9).

### Key findings

- Candidate-odor decoding stays near perfect through `K = 80` (mean AUC 0.996), then falls to 0.972 at `K = 160`, 0.792 at `K = 320`, and 0.658 at `K = 640`.
- A weight floor of 0.2 collapses AUC to ~0.50 by `K = 320`; 50% synapse dropout reaches mean AUC 0.803 at `K = 80` and 0.565 at `K = 160`.
- Blind reconstruction recovers a single memory at mean centered cosine 0.918 (`K = 1`) but falls to 0.390 at `K = 10`; peeling beats blending at higher load (matched cosine 0.559 vs 0.406 at `K = 10`) while over-counting (found/true 1.40).
- Correlated odors raise mean KC overlap from 0.050 (`rho = 0`) to 0.870 (`rho = 0.9`); at `K = 80`, mean AUC falls from 0.999 to 0.589.
- If synapses are observed only as a binary state plus noise (Dorkenwald et al. 2022 parameters), mean AUC falls to 0.652 at K = 160 (0.568 with 11% missed synapses), while continuous noise of the same size stays at 0.963.
- With real hemibrain PN→KC wiring, raw summed KC input makes codes overlap heavily (0.397 vs about 0.05 expected) and lowers AUC at K = 160 to 0.737; per-KC input normalization restores it (0.978 with degree normalization). A degree-matched random null behaves almost the same (the paired analysis shows a small deficit for real wiring, so this is not proof the wiring is random), so the large drop comes from unequal KC in-degree, not from the specific real connections.

![Figure 1: candidate-odor decoding vs number of stored memories](figures/fig1_decoding_vs_memories.png)

*Figure 1.* Mean conditioned AUC over 20 seeds stays near 1.0 through `K = 80` (0.996), then falls to 0.972 at `K = 160`, 0.792 at `K = 320`, and 0.658 at `K = 640`. This is an upper bound: exact weights, known candidate odors, and uncorrelated Uniform[0, 1) odors, with 100 distractors per run.

![Figure 2: candidate-odor decoding under EM measurement degradation](figures/fig2_measurement_degradation.png)

*Figure 2.* Lognormal noise alone barely changes performance (`sigma = 0.5` and `sigma = 1.0` stay close to perfect at every `K`). A floor of 0.2 collapses AUC to ~0.50 by `K = 320`, and 50% dropout collapses earlier (mean AUC 0.803 at `K = 80`, 0.565 at `K = 160`). These curves are for the current sum-of-drops decoder, which averages noise across 100 KCs; dropout is treated as unknown to the decoder, so the dropout curve is a pessimistic case. Parameters here are placeholders; Figure 6 uses values from Dorkenwald et al. 2022 (`sigma_ln` about 0.52, small/large ratio 0.224, about 11% missed synapses).

![Figure 3: blind reconstruction from depressed synapses](figures/fig3_blind_reconstruction.png)

*Figure 3.* Blind reconstruction from depressed KC→MBON synapses recovers a single memory at mean centered cosine 0.918 under perfect weights (identical under floor 0.2); at `K = 10` the mean falls to 0.390 as same-valence memories blend. Dropout of 0.5 lowers the `K = 1` mean to 0.872 and the `K = 10` mean to 0.366.

![Figure 4: peeling vs blend reconstruction](figures/fig4_peeling_vs_blend.png)

*Figure 4.* At K=1 the blend is slightly better (0.909 vs 0.885), since there is nothing to separate; from K≥2 peeling is better (0.559 vs 0.406 at K=10, 0.440 vs 0.273 at K=20). Blend found/true falls toward `1/K_c` (1.00 at `K = 1`, 0.22 at `K = 10`, 0.10 at `K = 20`), while peel over-counts (found/true 1.40 at `K = 10`, 1.39 at `K = 20`).

![Figure 5: candidate-odor decoding under correlated odors](figures/fig5_correlated_odors.png)

*Figure 5.* Mixing correlated odors raises mean KC overlap from 0.050 at `rho = 0` to 0.870 at `rho = 0.9`. At `K = 80`, mean conditioned AUC falls from 0.999 (`rho = 0`) to 0.952 (`rho = 0.5`), 0.798 (`rho = 0.75`), and 0.589 (`rho = 0.9`).

![Figure 6: candidate-odor decoding under continuous vs binary EM measurement](figures/fig6_realistic_measurement.png)

*Figure 6.* Continuous lognormal noise (`sigma = 0.52`) stays close to perfect weights (mean AUC 0.996 at `K = 80`, 0.963 at `K = 160`, 0.783 at `K = 320`). Binary depressed/naive synapses collapse earlier (mean AUC 0.652 at `K = 160` without dropout; 0.568 with dropout 0.11), near chance by `K = 320` (0.504 and 0.491).

### Real hemibrain wiring

Wiring comes from hemibrain v1.2.1 via neuPrint (1,919 KCs and 113 uniglomerular PNs fetched; 1,750 KCs after dropping 169 with no PN input at `min_synapses=3`; mean 5.6 PN partners per KC).

![Figure 7: candidate-odor decoding with real vs degree-matched PN→KC wiring](figures/fig7_real_vs_random_wiring.png)

*Figure 7.* Mean conditioned AUC over 20 seeds for real hemibrain wiring (`min_synapses=3`) is 0.859 at `K = 80`, 0.737 at `K = 160`, 0.649 at `K = 320`, and 0.575 at `K = 640`; the degree-matched random null is 0.886, 0.752, 0.646, and 0.584 at those loads, and real wiring at `min_synapses=5` is 0.853, 0.724, 0.629, and 0.564. Mean pairwise KC-code overlap is 0.397 for real wiring and 0.401 for the degree-matched random null, both without input normalization.

![Figure 8: candidate-odor decoding under KC input normalization](figures/fig8_input_normalization.png)

*Figure 8.* For real wiring, mean AUC at `K = 160` / `K = 320` is 0.737 / 0.649 with no normalization, 0.978 / 0.823 with degree normalization, and 0.945 / 0.765 with z-score; the degree-matched null is 0.752 / 0.646, 0.991 / 0.849, and 0.969 / 0.797 at the same loads. KC-code overlap is 0.397 vs 0.401 without normalization, about 0.10 with degree normalization, and about 0.05 with z-score.

### Glomerular odors

![Figure 9: candidate-odor decoding with glomerular odors](figures/fig9_glomerular_odors.png)

*Figure 9.* With one odor value shared by the PNs of a glomerulus, mean conditioned AUC over 20 seeds for real wiring at `K = 160` / `K = 320` is 0.715 / 0.617 with no normalization and 0.965 / 0.825 with degree normalization; the degree-matched null is 0.699 / 0.618 and 0.974 / 0.828 at those loads. At `K = 80` / `K = 640` the real-wiring means are 0.845 / 0.572 with no normalization and 0.997 / 0.646 with degree normalization; the degree-matched null is 0.843 / 0.567 and 0.999 / 0.656 at those loads.

With glomerular odors, real wiring is close to random wiring, with a small consistent deficit of about 1-2 AUC points (100-seed test, all four 95% intervals below zero); cause not yet known. Paired by seed (n = 20), the 95% t-interval on 19 degrees of freedom for the mean real-minus-degree-matched conditioned AUC excludes zero for six Figure 8 cells, all with real wiring lower: -0.026 at `K = 80` with no normalization, -0.003, -0.013, and -0.027 at `K = 80`, 160, and 320 with degree normalization, and -0.025 and -0.032 at `K = 160` and 320 with z-score (`results/paired_real_vs_null.csv`).

### Figures 10 to 13

![Figure 10: real KC-to-MBON wiring](figures/fig10_real_kc_mbon.png)

*Figure 10.* Real KC-to-MBON wiring (36 channels). The fractional-drop decoder loses accuracy as more memories are stored, and per-channel readability shows no positive link to channel coverage.

![Figure 11: binomial-tail vs fractional-drop decoder](figures/fig11_binomial_decoder.png)

*Figure 11.* A binomial-tail decoder beats the fractional-drop decoder at every load, and its per-channel AUC tracks channel coverage (Spearman +0.98 at K=320). Figure 14 later showed that this ranking depends on the assumed depression strength.

![Figure 12: noisy KC-to-MBON readout](figures/fig12_noisy_readout.png)

*Figure 12.* Noisy readout. The binomial decoder degrades gently with noise. The fractional decoder is fragile, but improves when sizes are reduced to weakened/normal labels.

![Figure 13: unknown starting weights](figures/fig13_unknown_baseline.png)

*Figure 13.* Unknown starting weights. A reference animal with wide individual variation is nearly as good as the true baseline, and with no reference at all the memory is still readable at light loads.

### Figures 14 to 17
![Figure 14: stacking and depression strength](figures/fig14_stacking.png)
*Figure 14.* Repeated weakening of the same connection ("stacking") is a main reason the fractional-drop decoder improves when weights are reduced to weakened/not labels; the gain shrinks as depression gets stronger. With strong depression (eta = 0.95) the fractional decoder beats the binomial decoder at up to 320 memories, so the ranking of the simple decoders depends on eta.

![Figure 15: likelihood decoder](figures/fig15_likelihood.png)
*Figure 15.* A likelihood decoder built from the hit-count model of learning (exact baseline, eta = 0.8) reaches 0.999 at 80 memories and 0.937 at 640 on exact weights, far above both simple decoders; under heavy noise its advantage disappears at high load. With a median baseline instead of the true one it is brittle (not shown; see Figure 16).

![Figure 16: reading memories without the starting weights](figures/fig16_no_baseline.png)
*Figure 16.* Without starting weights (eta = 0.8). Adding a fitted model of how starting weights are spread in each channel, and per-cell firing rates estimated from the wiring, lets the decoder match the binomial decoder that has the exact baseline (grey dashed line). A reference animal's lognormal parameters help little, because real starting weights are not lognormal.

![Figure 16b: by depression strength](figures/fig16_eta.png)
*Figure 16b.* The same comparison on noise-free labels at three depression strengths. The missing baseline is nearly free with strong depression and still costly with weak depression.

![Figure 17: how visible must depression be in EM](figures/fig17_visibility.png)
*Figure 17.* Readability against the fraction v of the depression that is visible in EM (eta = 0.6, the weak end of the measured range; 160 memories). Left, graded: every weakened synapse looks partly smaller. Right, all-or-none: each weakening leaves a full mark or none; dashed lines are decoders told v. With exact sizes and known starting weights any visible change suffices; with noise, and especially without starting weights, readability falls steeply as visibility drops.

## Data and attribution
Wiring comes from the hemibrain connectome v1.2.1 (FlyEM, Janelia Research Campus, with Google Research), accessed through neuPrint. The hemibrain data are licensed under CC-BY 4.0; data/hemibrain_kc_mbon.npz and the other wiring files in data/ are derived from it. If you use them, cite: Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443. https://doi.org/10.7554/eLife.57443
Fetching the data yourself requires a neuPrint account; scripts read the token from the NEUPRINT_TOKEN environment variable and never store it.

## How to run

```bash
pip install -e .
pytest
python scripts/fig1_decoding_vs_memories.py
python scripts/fig2_measurement_degradation.py
python scripts/fig3_blind_reconstruction.py
python scripts/fig4_peeling_vs_blend.py        # several minutes (hill-climbing)
python scripts/fig5_correlated_odors.py
python scripts/fig6_realistic_measurement.py
python scripts/fetch_hemibrain_pn_kc.py        # needs NEUPRINT_TOKEN; saves PN type names
python scripts/inspect_real_wiring.py
python scripts/fig7_real_vs_random_wiring.py
python scripts/fig8_input_normalization.py
python scripts/fig9_glomerular_odors.py        # needs pn_types from the fetch above
python scripts/paired_real_vs_null.py          # reads results/fig8.csv and results/fig9.csv
```

`pip install -e ".[dev]"` if you want pytest installed via the project's optional deps. Figures 1 to 9 write `results/fig1.csv` through `results/fig9.csv` and the PNGs under `figures/`. `scripts/paired_real_vs_null.py` reads `results/fig8.csv` and `results/fig9.csv` and writes `results/paired_real_vs_null.csv`. `scripts/fetch_hemibrain_pn_kc.py` also needs `neuprint-python` and writes `data/hemibrain_pn_kc.npz` (synapse counts, body IDs, and PN type names aligned to `pn_ids`); `scripts/inspect_real_wiring.py` writes `results/real_wiring_stats.csv`. Figure 9 needs a fresh fetch if an older npz has no `pn_types` array.

Figures 10 to 17 use the real KC→MBON wiring. Run them in this order, because later summaries and identity checks read earlier results. The wiring files are already in `data/`, so the two fetch scripts are only needed to download them again. Times are from one Windows laptop.

```bash
python scripts/fetch_hemibrain_kc_mbon.py       # optional; needs NEUPRINT_TOKEN
python scripts/fig10_real_kc_mbon.py
python scripts/fig10_summary.py
python scripts/fig11_binomial_decoder.py
python scripts/fig11_summary.py
python scripts/fig12_noisy_kc_mbon.py
python scripts/fig12_summary.py
python scripts/fig13_unknown_baseline.py
python scripts/fig13_summary.py
python scripts/make_figures_10_to_13.py
python scripts/fig14_stacking_diagnostic.py
python scripts/fig14_summary.py
python scripts/fig15_likelihood_decoder.py      # about 40 minutes
python scripts/fig15_summary.py
python scripts/fig16_prior_decoder.py           # about 2.5 hours
python scripts/fig16_summary.py
python scripts/fig17_visibility.py              # about 3 hours; checks itself against results/fig16_auc.csv
python scripts/fig17_summary.py
python scripts/make_figures_14_to_16.py         # also draws Figure 17
```

## Known limitations

- k-WTA breaks ties by preferring higher KC index; harmless with continuous random odors, but binary odors or integer synapse counts from real wiring would bias which KCs are active.
- Odors are independent Uniform[0, 1) vectors (one value per glomerulus since Figure 9), so two odors share about 10% of active KCs with degree normalization. Real odor pairs overlap more: 3-octanol and 4-methylcyclohexanol, which flies discriminate easily, share about 30% of responding KCs, and training on one odor depresses responses to others in proportion to their KC overlap (Hige et al. 2015). Decoding is therefore probably easier here than in reality.
- Depression compounds multiplicatively on repeated hits, so weight depth carries shared-KC information that may help or hurt decoding.
- The candidate decoder assumes known, uncorrelated candidate odors.
- Figure 1 reads exact weight depth, which real EM cannot do.
- Figure 2 parameters are placeholders (Figure 6 uses literature values), and dropout is treated as unknown to the decoder.
- Measurement parameters come from mouse cortical spines (L2/3 pyramidal cells), not fly Kenyon cell synapses.
- The peeling decoder assumes `η` and the coding level are known, and it over-counts memories.
- The odor-correlation parameter `rho` is a knob, not calibrated to real odor statistics.
- The starting KC→MBON weights are hemibrain synapse counts from an animal with its own life experience, so they are not truly naive.
- Input normalization is idealized.
- Figures 1–8 draw an independent value per PN; Figure 9 uses one value per glomerulus; real odors are correlated across glomeruli
- Real wiring is close to random wiring, with a small consistent deficit of about 1-2 AUC points (100-seed test, all four 95% intervals below zero); cause not yet known.
- Depression strength: Figures 14 to 16 used eta = 0.6, 0.8 and 0.95 with 0.8 as the default, and Figure 17 used 0.5 to 0.7. One pairing depresses the KC-to-MBON-γ1pedc synapse by about 90% in a living fly (Hige et al. 2015) and about 55% in an isolated brain (Yamada, Davidson & Hige 2024), so the tested values span the measured range and eta = 0.6 is its weak end. Depression also differs between compartments and KC types (α2 needs a 1-minute pairing where γ1pedc needs 1 second; at α/β KC synapses it fades within about 10 minutes), and pairing KC activity with the cGMP pathway potentiates the same synapses (Yamada et al. 2024); the model has one eta, depression only and no recovery. The structural (EM-visible) fraction of the depression is unknown; Figure 17 shows results depend strongly on it.
- Each memory weakens exactly one output channel, valence and channel are assigned at random, and learning itself is noise-free.
- The model-based decoders are given the true measurement noise model (dropout rate, and noise level where stated); only one PN→KC and KC→MBON wiring (one animal) is used.
- The Figure 16 sweep was run before the corresponding prediction was logged (see docs/decision_log.md).

## Roadmap

- [x] Blind decoder (no candidate list; recover odors from depressed synapses via `J`)
- [x] Peeling decoder (unmix same-valence memories)
- [x] Correlated odors
- [x] Real hemibrain PN→KC wiring (Figures 7–8)
- [x] Odors organized by glomerulus (Figure 9)
- [x] Real KC→MBON wiring (Figures 10–11)
- [x] Noisy EM readout and unknown starting weights (Figures 12–13)
- [x] Model-based decoders: hit-count likelihood, fitted baseline, per-KC firing rates (Figures 14–16)
- [x] EM visibility of depression (Figure 17)
- [ ] Odor similarity calibrated to measured KC overlap
- [ ] Figure 17 at the strong end of the measured eta (about 0.9)
- [ ] Route memories to real compartments (DAN-to-compartment map)
- [ ] Model-mismatch tests: compartment-specific eta and lifetime, recovery, potentiation, noisy learning
- [ ] Second animal (FlyWire) as reference animal
- [ ] Preprint
