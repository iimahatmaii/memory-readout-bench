# memory-readout-bench

**Can a learned memory be read from a static wiring diagram?** This repository is a simulation benchmark for that question, built on the fruit fly mushroom body with real connectome wiring. I simulate dopamine-gated learning on the hemibrain's Kenyon-cell-to-output-neuron synapses, degrade the weights the way electron microscopy (EM) would, and measure how well decoders can tell which odors the simulated fly learned.

**Main result, in this model:** the limit is set less by the decoder than by biology.

- A decoder that models how memories are written, and how often each Kenyon cell fires, recovers learned odors almost perfectly from exact synapse sizes when the pre-learning weights are known: AUC 0.9998 at 80 stored memories and 0.979 at 640 (chance is 0.5).
- Without the animal's pre-learning weights, modelling their spread still gives AUC 0.931 at 80 memories under typical EM noise, against 0.993 when the same decoder is given the true pre-learning weights. This assumes each weakened synapse looks clearly smaller in EM.
- What decides readability is whether learning leaves an EM-visible trace. In isolated-brain recordings the weakening at these synapses is a change in transmitter release. If only half of it shows up as a change in synapse size, readability with typical noise and no pre-learning weights falls to 0.60 at 160 memories (at `η = 0.6`, the weak end of the measured range). That fraction has not been measured.

**Status:** work in progress; simulation only; not peer reviewed. The best decoder shares the model's assumptions, so its scores are upper bounds (see [What this does not show](#what-this-does-not-show)).

## The task

Each run simulates one fly:

1. The fly learns `K` odors (`K` = 80 to 640). Each learned odor weakens the synapses from its active Kenyon cells (KCs) onto one output channel.
2. The decoder receives the input wiring, the KC-to-output synapse weights after learning (exact, or degraded as EM would degrade them), and an unlabelled list of `2K` candidate odors: the `K` learned ones and `K` distractors that were never learned.
3. It scores every candidate. Performance is the conditioned AUC: the probability that a randomly chosen learned odor scores higher than a randomly chosen distractor (0.5 = chance, 1 = perfect). Decoders also name the channel each odor was learned in.

Results are means over 50 independent runs (seeds) per condition (Figure 17: 20, or 10 for its model-based decoders at `η` = 0.5 and 0.7), and decoders are compared on the same runs.

This is a recognition task (is this odor stored?), not recall (what is stored?), because the decoder is given the candidates. That is also the form of the simplest real test: train some flies on odor A and others on odor B, then ask which odor each connectome stored. Early experiments without a candidate list are in [docs/early_results.md](docs/early_results.md).

Why 80 to 640 memories? A lab fly is trained on one or two odors, but its synapses also carry an unknown history of everything else it has learned. `K` stands in for that background and maps how readability degrades with load.

## Model

- **Input wiring.** Real hemibrain v1.2.1 wiring from 113 uniglomerular projection neurons (PNs, 55 glomeruli) to 1,750 KCs. The other 169 of 1,919 KCs have no PN input at 3 or more synapses and are dropped. Each KC averages its PN inputs (degree normalization), and the 5% most driven KCs fire (k-winners-take-all, 88 KCs per odor), a stand-in for APL inhibition.
- **Odors.** One Uniform[0, 1) value per glomerulus, shared by that glomerulus's PNs. Two random odors share about 10% of their active KCs.
- **Output wiring.** Real hemibrain KC-to-MBON synapse counts, grouped into 36 MBON-type channels (71 cells; types as in Li et al. 2020), used as the pre-learning weights `W0`.
- **Learning.** Each memory picks one channel at random and multiplies the weights of the odor's active KCs in that channel by `(1 − η)`. After `K` memories `W = W0 · (1 − η)^h`, where `h` counts the memories that weakened that synapse. The default is `η = 0.8`; values from 0.5 to 0.95 are tested.
- **Measurement.** The decoder sees exact weights, or weakened/not-weakened labels, with lognormal size noise (`σ = 0.52`, "typical", or `σ = 1.04`, "heavy") and missed synapses (11% or 22%). The typical values come from EM of mouse cortex (Dorkenwald et al. 2022); heavy is twice typical. Figure 17 adds a visibility `v`: the fraction of the weakening that shows up as a change in size.
- **Decoders.** Two simple ones: the fractional drop in an odor's drive into each channel, and a binomial test of how many of the odor's synapses look weakened. And a model-based one: the likelihood ratio of "learned in this channel" against "not learned", from a model of the hidden hit counts `h`, with per-KC firing rates and, when the pre-learning weights are unknown, a per-channel lognormal model of them fitted by expectation–maximization.

**What each decoder is told.** All decoders get the true input wiring, so they compute each candidate odor's exact KC code (real KC responses vary from trial to trial; this has not been tested yet), and they know which KC–MBON pairs are connected.

| Decoder | Pre-learning weights | Also told |
| --- | --- | --- |
| Fractional, binomial | True `W0`, or each channel's median observed weight | Binomial: a synapse counts as weakened below half of `W0` |
| Model-based, `W0` known | True `W0` | The learning rule and `η`; the measurement's noise level and dropout rate; per-KC firing rates estimated from the model's own odor distribution (where stated) |
| Model-based, `W0` unknown | A lognormal per channel, fitted to the observed weights | The learning rule; the dropout rate; on labels, the size of a weakened label (0.2 of the starting size); on exact sizes the step is fitted; per-KC firing rates as above |

## Main results

### 1. The information is there, and simple decoders leave most of it unused (Figure 15)

![Figure 15: likelihood decoder](figures/fig15_likelihood.png)

With exact weights and known pre-learning weights (`η = 0.8`), the model-based decoder scores 0.999 at 80 memories and 0.937 at 640, or 0.979 at 640 with per-KC firing rates (Figure 16). The binomial and fractional decoders score 0.735 and 0.574 at 640. Most of the gain comes from one constraint: a learned odor must have every one of its synapses in its channel weakened, so a single untouched synapse is strong evidence against it. Under heavy noise the advantage disappears at high load.

### 2. Pre-learning weights can be modelled instead of known (Figure 16)

![Figure 16: reading memories without the pre-learning weights](figures/fig16_no_baseline.png)

Without pre-learning weights, on weakened/not-weakened labels with typical EM noise, the model-based decoder scores 0.931 at 80 memories and 0.725 at 640. Given the true pre-learning weights, the same decoder scores 0.993 and 0.834, so not knowing them costs about 0.06 to 0.11 AUC. These label results assume every weakened synapse looks clearly smaller in EM (0.2 of its starting size) whatever `η` is; Figure 17 shows what happens when less of the weakening is visible. Plugging in each channel's median weight instead is brittle (0.56 at 80 memories, `η = 0.6`, noise-free labels). Giving the decoder the true lognormal parameters of this fly's pre-learning weights, instead of fitting them, helps a little under noise (+0.02 to +0.03) and can hurt on exact sizes at weak depression (down to −0.06), because real synapse counts are not lognormal (median Kolmogorov–Smirnov statistic 0.174 across the 36 channels).

![Figure 16b: by depression strength](figures/fig16_eta.png)

How much the missing pre-learning weights cost depends on the depression strength: on noise-free labels at 80 memories the model-based decoder scores 0.990 at `η = 0.95` and 0.886 at `η = 0.6`.

### 3. Readability depends on how visible the weakening is in EM (Figure 17)

![Figure 17: how visible must depression be in EM](figures/fig17_visibility.png)

Model-based decoder, graded visibility (every weakened synapse looks partly smaller), `η = 0.6` (the weak end of the measured range), 160 memories:

| Visible fraction `v` | Exact sizes, known `W0` | Typical EM noise, known `W0` | Typical EM noise, unknown `W0` |
| --- | --- | --- | --- |
| 1 | 0.999 | 0.956 | 0.829 |
| 0.5 | 0.999 | 0.802 | 0.602 |
| 0.25 | 0.999 | 0.640 | 0.516 |

With exact sizes and known pre-learning weights, any visible change suffices. Without the pre-learning weights, even exact sizes fall from 0.933 at full visibility to 0.572 at half, because a small visible step cannot be told apart from the natural spread of synapse sizes. In the all-or-none form (each weakening leaves a full mark or none), a decoder that assumes every memory leaves a mark fails with exact sizes and known `W0` at half visibility (0.519), while one told `v` scores 0.949.

### Supporting results (Figures 10 to 14)

These figures trace how the decoders above were reached on the real output wiring.

![Figure 10: real KC-to-MBON wiring](figures/fig10_real_kc_mbon.png)

*Figure 10.* Real KC-to-MBON wiring (36 channels). The fractional-drop decoder loses accuracy as more memories are stored, and per-channel readability shows no positive link to channel coverage.

![Figure 11: binomial-tail vs fractional-drop decoder](figures/fig11_binomial_decoder.png)

*Figure 11.* A binomial-tail decoder beats the fractional-drop decoder at every load, and its per-channel AUC tracks channel coverage (Spearman +0.98 at K=320). Figure 14 later showed that this ranking depends on the assumed depression strength.

![Figure 12: noisy KC-to-MBON readout](figures/fig12_noisy_readout.png)

*Figure 12.* Noisy readout. The binomial decoder degrades gently with noise. The fractional decoder is fragile, but improves when sizes are reduced to weakened/normal labels.

![Figure 13: unknown starting weights](figures/fig13_unknown_baseline.png)

*Figure 13.* Unknown pre-learning weights. Here the decoders get a noisy estimate of each connection's starting weight (labelled "reference" in the plot) instead of the true one. Small errors (σ up to 0.5) cost almost nothing. Large errors (σ = 1.0) cost about 0.09 AUC for the binomial decoder under typical EM noise (0.846 vs 0.935 at 80 memories). With no estimate at all, the memory is still readable at light loads (0.800).

![Figure 14: stacking and depression strength](figures/fig14_stacking.png)

*Figure 14.* Repeated weakening of the same connection ("stacking") is a main reason the fractional-drop decoder improves when weights are reduced to weakened/not labels; the gain shrinks as depression gets stronger. With strong depression (`η = 0.95`) the fractional decoder beats the binomial decoder at up to 320 memories, so the ranking of the simple decoders depends on `η`.

## What this does not show

1. **Recognition, not recall.** The decoder ranks a given list of candidate odors. Without a list, the early toy model rebuilds a single memory from the wiring (centered cosine 0.92), but ten memories blend (0.39; [docs/early_results.md](docs/early_results.md)).
2. **The scores are upper bounds.** The model-based decoder assumes the same learning rule that generated the data and is told what the table in [Model](#model) lists, including each candidate odor's exact KC code. Two mismatches have been tested: real pre-learning weights are not lognormal (the decoder still works), and all-or-none visibility (it fails unless told `v`). Systematic mismatch tests are next, starting with errors in the KC code.
3. **Odors are less similar than real ones.** Two model odors share about 10% of their active KCs. 3-octanol and 4-methylcyclohexanol, which flies tell apart easily, share about 30% (Hige et al. 2015). How much more similar distractors would lower these AUCs has not yet been measured in this model.
4. **Learning is simplified.** Each memory weakens one randomly chosen channel, by the same factor, permanently and without noise. One pairing weakens the KC-to-MBON-γ1pedc synapse by about 90% in a living fly (Hige et al. 2015) and about 55% in an isolated brain (Yamada, Davidson & Hige 2024), so the tested `η` values span the measured range. Real depression also differs between compartments and KC types, fades within about 10 minutes at some synapses, and coexists with a slower potentiation (Yamada et al. 2024).
5. **The measurement is borrowed, and there is one animal.** The EM noise parameters come from mouse cortex, not fly. Whether the weakening is structurally visible is unknown. All results use one fly's wiring, whose "pre-learning" weights already carry that fly's own experience.

## The experiment this points to

The missing number is the structural fraction of learning-induced depression at KC-to-MBON synapses. It could be measured by comparing synapse number and size (for example T-bar or active-zone size) in a well-studied compartment such as γ1pedc (Aso et al. 2014; Hige et al. 2015) between flies trained on a known odor and untrained controls. Figure 17 translates that fraction into expected readability.

## Related work

Reconstructing stored patterns from synaptic connectivity has been studied theoretically in recurrent attractor networks (Goldt et al. 2023). This project asks the same kind of question for a feedforward circuit where the storage site and learning rule are known, on real wiring, with an explicit EM measurement model.

## How this was built

- Python (NumPy, SciPy) with 142 tests (`pytest`). When a figure reuses an earlier condition, its script checks that it reproduces the earlier numbers exactly (to 1e-9).
- [docs/decision_log.md](docs/decision_log.md) records every modelling choice, run and result with its date; corrections are added as new rows rather than by editing old ones.
- From Figure 12 on, a prediction with six checkable parts was written into the decision log before each run and scored afterwards: 3, 5, 4, 1, 2 and 6 of 6 parts right for Figures 12 to 17. The Figure 16 prediction was logged after its sweep had started, and the Figure 17 prediction after seeing one seed's fitted step sizes.
- The project was built with AI assistance. Claude (Anthropic) helped design the experiments, wrote the logged predictions, and helped interpret the results and draft this README. Coding agents in the Cursor editor wrote most of the code from written specifications. I chose the direction, reviewed every plan and result, ran every experiment and kept the record.

## Data and attribution

Wiring comes from the hemibrain connectome v1.2.1 (FlyEM, Janelia Research Campus, with Google Research), accessed through neuPrint. The hemibrain data are licensed under CC-BY 4.0; data/hemibrain_kc_mbon.npz and the other wiring files in data/ are derived from it. If you use them, cite: Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443. https://doi.org/10.7554/eLife.57443

Fetching the data yourself requires a neuPrint account; scripts read the token from the NEUPRINT_TOKEN environment variable and never store it.

## How to run

```bash
pip install -e .
pytest
```

`pip install -e ".[dev]"` if you want pytest installed via the project's optional deps. The wiring files are already in `data/`, so the two fetch scripts are only needed to download them again.

Figures 10 to 17 (current model). Run them in this order, because later summaries and identity checks read earlier results. Times are from one Windows laptop.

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

Figures 1 to 9 (early model; see [docs/early_results.md](docs/early_results.md)):

```bash
python scripts/fig1_decoding_vs_memories.py
python scripts/fig2_measurement_degradation.py
python scripts/fig3_blind_reconstruction.py
python scripts/fig4_peeling_vs_blend.py        # several minutes (hill-climbing)
python scripts/fig5_correlated_odors.py
python scripts/fig6_realistic_measurement.py
python scripts/fetch_hemibrain_pn_kc.py        # optional; needs NEUPRINT_TOKEN; saves PN type names
python scripts/inspect_real_wiring.py
python scripts/fig7_real_vs_random_wiring.py
python scripts/fig8_input_normalization.py
python scripts/fig9_glomerular_odors.py        # needs pn_types from the fetch above
python scripts/paired_real_vs_null.py          # reads results/fig8.csv and results/fig9.csv
```

Figures 1 to 9 write `results/fig1.csv` through `results/fig9.csv` and the PNGs under `figures/`. `scripts/paired_real_vs_null.py` reads `results/fig8.csv` and `results/fig9.csv` and writes `results/paired_real_vs_null.csv`. `scripts/fetch_hemibrain_pn_kc.py` also needs `neuprint-python` and writes `data/hemibrain_pn_kc.npz` (synapse counts, body IDs, and PN type names aligned to `pn_ids`); `scripts/inspect_real_wiring.py` writes `results/real_wiring_stats.csv`. Figure 9 needs a fresh fetch if an older npz has no `pn_types` array.

## Other limitations

- k-WTA breaks ties by preferring higher KC index; harmless with continuous random odors, but binary odors or integer inputs would bias which KCs are active.
- Depression compounds multiplicatively on repeated hits, so weight depth carries information about shared KCs that may help or hurt decoding.
- Degree normalization is an idealized stand-in for how real KCs might compensate for their number of inputs.
- The real PN-to-KC wiring decodes slightly worse than degree-matched random wiring (about 1 to 2 AUC points); the cause is not yet known ([docs/early_results.md](docs/early_results.md)).
- The Figure 16 sweep was run before its prediction was logged (see [docs/decision_log.md](docs/decision_log.md)).
- Limitations specific to Figures 1 to 9 are listed in [docs/early_results.md](docs/early_results.md).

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
- [ ] Figure 17 at the strong end of the measured η (about 0.9)
- [ ] Route memories to real compartments (DAN-to-compartment map)
- [ ] Model-mismatch tests: compartment-specific η and lifetime, recovery, potentiation, noisy learning
- [ ] Second animal (FlyWire) as reference animal
- [ ] Preprint

## References

- Aso, Y., Hattori, D., Yu, Y., et al. (2014). The neuronal architecture of the mushroom body provides a logic for associative learning. eLife 3:e04577.
- Dorkenwald, S., et al. (2022). Binary and analog variation of synapses between cortical pyramidal neurons. eLife 11:e76120.
- Goldt, S., Krzakala, F., Zdeborová, L., & Brunel, N. (2023). Bayesian reconstruction of memories stored in neural networks from their connectivity. PLoS Computational Biology 19(1):e1010813.
- Hige, T., Aso, Y., Modi, M. N., Rubin, G. M., & Turner, G. C. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in Drosophila. Neuron 88:985–998.
- Li, F., Lindsey, J. W., Marin, E. C., et al. (2020). The connectome of the adult Drosophila mushroom body provides insights into function. eLife 9:e62576.
- Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443.
- Yamada, D., Davidson, A. M., & Hige, T. (2024). Cyclic nucleotide-induced bidirectional long-term synaptic plasticity in Drosophila mushroom body. Journal of Physiology 602:2019–2045.
