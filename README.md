# memory-readout-bench

**Can a learned memory be read from a static wiring diagram?** This repository is a simulation benchmark for that question, built on the fruit fly mushroom body with real connectome wiring. I simulate dopamine-gated learning on the hemibrain's Kenyon-cell-to-output-neuron synapses, degrade the weights the way electron microscopy (EM) would, and measure how well decoders can tell which odor the simulated fly learned. The setting is the Memory Decoding Challenge's own proposed fly experiment, [Experiment 01](https://aspirationalneuroscience.org/experiments/): train a fly to associate one of about 32 odors with shock, then name that odor from its connectome ([how the benchmark maps onto it](#relation-to-the-challenges-fly-experiment)).

## Experiment 01 in silico: the short answer

In this model, the trained odor can be named out of 32 real odors in almost every fly, even without the fly's pre-learning synapse sizes, **if the shock memory sits in the γ1pedc compartment and one pairing visibly shrinks those synapses in EM by about 60% or more**. Whether learning leaves a structural change that large has not been measured; that is the experiment this benchmark points to ([below](#the-experiment-this-points-to)).

![Figure 19c: naming a real odor out of 32 against the visible shrink per memory, γ1pedc versus a random channel](figures/fig19c_y1pedc_visibility.png)

*Figure 19c.* Probability of naming the trained odor out of 32 (right axis: bits; 5 bits means always right) against how much one pairing visibly shrinks a synapse in EM. Orange: memory in γ1pedc (MBON11); blue: memory on a random output channel. Circles: a fly with no other memories; squares: 160 other memories. Real odors, typical EM noise, 96 flies per point.

What decides the answer, from the largest effect down:

1. **Where the memory is stored.** MBON-γ1pedc>α/β, the output neuron of the best-studied shock compartment, receives input from 1,526 of the 1,750 Kenyon cells, the most of any output channel, so a memory there marks about 77 of the odor's 88 active cells. With the weakening fully visible, a γ1pedc memory was named in all 96 flies at every load; on a random channel, 72% of the time with one memory and 51% with 160 (Figure 19b). A 12-fly check with the memory on MBON22, a non-shock channel with 82% coverage, gave the same perfect score, so the advantage is coverage, not the compartment's identity.
2. **How much of the weakening is visible in EM.** Without pre-learning weights, a γ1pedc memory is named in 86% to 100% of flies once one pairing visibly shrinks its synapses by 60% or more, in 50% to 69% at a 50% shrink, and in under 10% at a 37% shrink (Figure 19c). One pairing weakens these synapses by about 55% to 90% in recordings (Hige et al. 2015; Yamada, Davidson & Hige 2024), so a visible shrink of 60% or more needs strong learning (`η = 0.9`) with at least half of it visible, or `η = 0.6` with all of it visible; at the isolated-brain value (about 55%) even full visibility falls just short.
3. **Whether the pre-learning weights are known.** A decoder given each synapse's starting size names a γ1pedc memory in at least 96% of flies even at a 37% shrink (Figure 19c). A real experiment can only approximate those weights, for example from untrained flies or species averages.

What matters less than expected: real odors cost nothing significant compared with random ones (Figure 19b); similar distractor odors cost little, and 10% wrong Kenyon cells in the predicted odor codes cost little if the decoder tolerates a few mismatches (Figure 18).

**Status:** work in progress; simulation only; not peer reviewed. The decoders share the model's assumptions and are given each candidate odor's Kenyon-cell code, so their scores are upper bounds. Each memory weakens a single output channel, and all results use one fly's wiring (see [What this does not show](#what-this-does-not-show)). The main results below are numbered in the order they were run; results 8 and 9 are the short answer above.

## The task

Each run simulates one fly:

1. The fly learns `K` odors (`K` = 80 to 640 in Figures 10 to 18; 1 to 640 in Figures 19a to 21). Each learned odor weakens the synapses from its active Kenyon cells (KCs) onto one output channel.
2. The decoder receives the input wiring, the KC-to-output synapse weights after learning (exact, or degraded as EM would degrade them), and an unlabelled list of `2K` candidate odors: the `K` learned ones and `K` distractors that were never learned.
3. It scores every candidate. Performance is the conditioned AUC: the probability that a randomly chosen learned odor scores higher than a randomly chosen distractor (0.5 = chance, 1 = perfect). Decoders also name the channel each odor was learned in.

Results are means over 50 independent runs (seeds) per condition (Figure 17: 20, or 10 for its model-based decoders at `η` = 0.5 and 0.7), and decoders are compared on the same runs. From Figure 19a on, the task is the challenge's own: each trained odor is ranked against 31 untrained odors and scored as the probability of naming it, and in bits, on fresh flies (seeds 5000 onward; Figures 19b and 19c: 96 flies, seeds 6000 onward).

This is a recognition task (is this odor stored?), not recall (what is stored?), because the decoder is given the candidates. It is also the form of the challenge's own fly experiment ([below](#relation-to-the-challenges-fly-experiment)), where the decoder picks the trained odor from a list of about 32. Early experiments without a candidate list are in [docs/early_results.md](docs/early_results.md).

Why 80 to 640 memories? A lab fly is trained on one or two odors, but its synapses also carry an unknown history of everything else it has learned. `K` stands in for that background and maps how readability degrades with load.

## Model

- **Input wiring.** Real hemibrain v1.2.1 wiring from 113 uniglomerular projection neurons (PNs, 55 glomeruli) to 1,750 KCs. The other 169 of 1,919 KCs have no PN input at 3 or more synapses and are dropped. Each KC averages its PN inputs (degree normalization), and the 5% most driven KCs fire (k-winners-take-all, 88 KCs per odor), a stand-in for APL inhibition.
- **Odors.** One Uniform[0, 1) value per glomerulus, shared by that glomerulus's PNs. Two random odors share about 10% of their active KCs. Figures 19b and 19c use 32 real odors instead, from measured receptor responses (DoOR; see [Data and attribution](#data-and-attribution)); in the model their codes share 12.6% of active KCs on average.
- **Output wiring.** Real hemibrain KC-to-MBON synapse counts, grouped into 36 MBON-type channels (71 cells; types as in Li et al. 2020), used as the pre-learning weights `W0`.
- **Learning.** Each memory picks one channel at random (in Figures 19b and 19c the trained memory goes to a shock compartment instead) and multiplies the weights of the odor's active KCs in that channel by `(1 − η)`. After `K` memories `W = W0 · (1 − η)^h`, where `h` counts the memories that weakened that synapse. The default is `η = 0.8`; values from 0.5 to 0.95 are tested.
- **Measurement.** The decoder sees exact weights, or weakened/not-weakened labels, with lognormal size noise (`σ = 0.52`, "typical", or `σ = 1.04`, "heavy") and missed synapses (11% or 22%). The typical values come from EM of mouse cortex (Dorkenwald et al. 2022); heavy is twice typical. Figure 17 adds a visibility `v`: the fraction of the weakening that shows up as a change in size.
- **Decoders.** Two simple ones: the fractional drop in an odor's drive into each channel, and a binomial test of how many of the odor's synapses look weakened. And a model-based one: the likelihood ratio of "learned in this channel" against "not learned", from a model of the hidden hit counts `h`, with per-KC firing rates and, when the pre-learning weights are unknown, a per-channel lognormal model of them fitted by expectation–maximization. A tolerant version (Figure 18) caps how much one unweakened synapse can count against an odor.

**What each decoder is told.** All decoders get the true input wiring, so they compute each candidate odor's exact KC code (real KC responses vary from trial to trial; Figure 18 tests wrong codes), and they know which KC–MBON pairs are connected.

| Decoder | Pre-learning weights | Also told |
| --- | --- | --- |
| Fractional, binomial | True `W0`, or each channel's median observed weight | Binomial: a synapse counts as weakened below half of `W0` |
| Model-based, `W0` known | True `W0` | The learning rule and `η`; the measurement's noise level and dropout rate; per-KC firing rates estimated from the model's own odor distribution (where stated); in Figure 21, optionally the size of the visible step |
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

### 4. Wrong Kenyon cells and similar odors: a tolerant decoder holds up (Figure 18)

![Figure 18: robustness to wrong KC codes and similar odors](figures/fig18_robustness.png)

A real decoder must predict each candidate odor's KC code from the wiring, and real KC responses vary. Figure 18 swaps a fraction ε of each candidate's 88 active KCs for wrong ones (every decoder gets the same wrong codes), and separately makes each distractor share 30% or 50% of its KCs with a learned odor. It uses a fresh block of runs (seeds 5000 to 5019, `η = 0.8`). AUC at 160 memories:

| Condition | ε = 0 | 0.05 | 0.10 | 0.20 |
| --- | --- | --- | --- | --- |
| Exact sizes, known `W0`: model-based | 1.000 | 0.941 | 0.809 | 0.659 |
| Exact sizes, known `W0`: model-based, tolerant | 0.998 | 0.995 | 0.990 | 0.963 |
| Exact sizes, known `W0`: binomial | 0.906 | 0.898 | 0.886 | 0.867 |
| Typical EM noise, known `W0`: model-based | 0.982 | 0.973 | 0.955 | 0.903 |
| Typical EM noise, unknown `W0`: model-based | 0.900 | 0.888 | 0.869 | 0.813 |

On exact sizes the standard model-based decoder is fragile: it treats one untouched synapse as near-proof that an odor was not learned, so a few wrong cells sink a learned odor, and at 10% wrong cells it falls below the binomial decoder. Capping how much one synapse can count against an odor (a log-likelihood floor of log 0.05 instead of log 10⁻¹²) removes most of that loss and costs little when the code is right (0.998 against 1.000 at 160 memories, 0.941 against 0.980 at 640). With typical EM noise the decoder already expects odd-looking synapses: the cap changes nothing with known `W0` (and lowers the decoder without `W0` by 0.01 to 0.02), and 10% wrong cells cost about 0.03. Similar distractors cost little: with typical noise and known `W0`, 0.982, 0.981 and 0.953 at about 10%, 30% and 50% overlap. These distractors are blends of a random odor and a learned one, a stand-in for real odor pairs.

### 5. Naming the trained odor out of 32, as in the challenge's Experiment 01 (Figure 19a)

![Figure 19a: naming the trained odor out of 32](figures/fig19_identification.png)

Each learned odor is treated in turn as the one the fly was trained on and ranked against the same 31 untrained odors. The fly's other memories are unknown background, and the decoder is not told which channel holds the memory. Chance is 1/32; always right is worth 5 bits. Probability of naming the right odor (bits in brackets), `η = 0.8`:

| Readout and decoder | 1 memory | 20 | 160 | 640 |
| --- | --- | --- | --- | --- |
| Exact sizes, known `W0`, model-based | 1.000 (5.0) | 1.000 (5.0) | 0.981 (4.8) | 0.817 (3.4) |
| Typical EM noise, known `W0`, model-based | 0.985 (4.8) | 0.990 (4.9) | 0.876 (3.8) | 0.419 (1.1) |
| Typical EM noise, unknown `W0`, model-based | 0.810 (3.4) | 0.828 (3.5) | 0.630 (2.2) | 0.260 (0.5) |
| Same, with 10% wrong KCs | 0.770 (3.1) | 0.770 (3.1) | 0.521 (1.6) | 0.171 (0.2) |

Naming one odor out of 32 is much harder than AUC suggests, because the trained odor must beat all 31 others: the realistic decoder (last two rows) has AUC 0.900 at 160 memories but names the right odor 63% of the time. For a fly with few other memories it is right about 80% of the time. Two flies decoded correctly out of two would already be significant against chance (p < 0.001). These numbers assume that the weakening is fully visible in EM (`v = 1`) and use random odors; Figure 17 shows how fast readability falls when less of the weakening is visible. With 20 or more memories, trials within one fly share the fly and the odor panel, so the error bars in the figure are too narrow; the 1-memory column uses 200 separate flies.

### 6. Naming the trained odor when only part of the weakening is visible (Figure 20)

![Figure 20: naming the trained odor out of 32 vs EM visibility](figures/fig20_visibility_identification.png)

Figure 20 repeats the 1-of-32 test of Figure 19a with typical EM noise when only a fraction `v` of each memory's weakening shows up as a smaller synapse (graded visibility, as in Figure 17), at the two ends of the measured learning strength (`η = 0.6` and `0.9`). Probability of naming the right odor:

| `η` | `v` | Visible shrink per memory | No `W0`, 1 memory | No `W0`, 160 memories | Known `W0`, 160 memories |
| --- | --- | --- | --- | --- | --- |
| 0.9 | 1 | 90% | 0.860 | 0.803 | 0.886 |
| 0.9 | 0.5 | 68% | 0.600 | 0.523 | 0.806 |
| 0.9 | 0.25 | 44% | 0.170 | 0.134 | 0.468 |
| 0.6 | 1 | 60% | 0.410 | 0.384 | 0.714 |
| 0.6 | 0.5 | 37% | 0.080 | 0.068 | 0.371 |
| 0.6 | 0.25 | 20% | 0.040 | 0.034 | 0.138 |

Strength and visibility combine into one number, the visible shrink per memory, `1 − (1 − η)^v`. Without pre-learning weights the decoder names the odor at least half the time once that shrink reaches about two thirds; then two correctly decoded flies out of two would be significant against chance (p < 0.001). At a shrink of half or less it is rarely right, and knowing the pre-learning weights matters most there. With one or twenty memories the model-based decoders cannot fit the size of the visible step from the fly's own weights (at `η = 0.9`, `v = 1` the true step is 0.1; the fits are about 0.3 to 0.9), so for a lightly trained fly the step may need to be measured separately and given to the decoder; Figure 21 tests this. The fly experiment's planners would therefore need two numbers: the learning strength in the compartment they read, and how much of it is structural.

### 7. Telling the decoder the visible step (Figure 21)

![Figure 21: naming the trained odor out of 32 when the decoder is told the visible step](figures/fig21_told_step.png)

Figure 21 uses the same flies, the same 31-odor panel and the same noisy weights as Figure 20, and scores each fly three ways: the decoder fits the visible step `r` from the fly's own synapses (Figure 20's decoders, reproduced exactly), it is told the true visible step `(1 − η)^v`, or it is told the physiological step `1 − η`, as an experimenter would who assumes every pairing is fully visible in EM. It still fits everything else. Probability of naming the right odor for a fly with one memory:

| `η` | `v` | Visible shrink per memory | Known `W0`: fitted / told true / told `1 − η` | No `W0`: fitted / told true / told `1 − η` |
| --- | --- | --- | --- | --- |
| 0.9 | 1 | 90% | 0.95 / 1.00 / 1.00 | 0.86 / 0.95 / 0.95 |
| 0.9 | 0.75 | 82% | 0.93 / 0.99 / 0.99 | 0.77 / 0.84 / 0.83 |
| 0.9 | 0.5 | 68% | 0.87 / 0.96 / 0.60 | 0.60 / 0.63 / 0.27 |
| 0.6 | 1 | 60% | 0.82 / 0.93 / 0.93 | 0.41 / 0.47 / 0.47 |
| 0.6 | 0.75 | 50% | 0.73 / 0.87 / 0.81 | 0.19 / 0.32 / 0.24 |
| 0.6 | 0.5 | 37% | 0.49 / 0.67 / 0.24 | 0.08 / 0.13 / 0.08 |

(At `v = 1` the true step and `1 − η` are the same number.) With known pre-learning weights, the true step helps at every visibility, most where the shrink is small, and a lightly trained fly is named almost always (0.96 to 1.00, close to the full 5 bits) once the shrink reaches about two thirds. Without pre-learning weights the gain is small (0.03 to 0.13), so there the limit is not knowing each synapse's starting size, not the step. Telling the decoder a step that is too large is worse than letting it fit: assuming the full physiological step when only half of it is visible drops a one-memory fly from 0.87 to 0.60 with known `W0` and from 0.60 to 0.27 without it at `η = 0.9`; overstating the step's logarithm by a third (`v = 0.75`) costs little. Understating the step was not tested. With 160 memories the fits are already close to the truth, and telling the true step adds 0.02 to 0.12 with known `W0` and 0.02 to 0.07 without. For the fly experiment, the size of the visible step is worth measuring in trained and untrained flies, but an assumed value that is too large does harm.

### 8. Real odors and shock compartments (Figure 19b)

![Figure 19b: naming a real odor out of 32, by where the memory is stored](figures/fig19b_real_odors.png)

Figure 19b runs Experiment 01 with 32 real odors: their glomerular response patterns come from DoOR, the consensus database of measured receptor responses, and include benzaldehyde, 3-octanol and 4-methylcyclohexanol. The trained memory goes to a random channel, to a random shock channel (the 21 of 36 channel types whose dendrites lie in compartments targeted by PPL1 dopamine neurons; Aso et al. 2014), or to MBON-γ1pedc>α/β (MBON11), the best-studied shock compartment. The decoder searches all 36 channels or only the shock channels. Settings follow Figure 19a's realistic case (η = 0.8, typical EM noise, weakening fully visible); 96 flies per load, one trial each. Probability of naming the trained odor, without pre-learning weights:

| Memory stored in | Decoder searches | 1 memory | 20 memories | 160 memories |
| --- | --- | --- | --- | --- |
| Random channel, random odors | All channels | 0.78 | 0.81 | 0.51 |
| Random channel, real odors | All channels | 0.72 | 0.79 | 0.51 |
| Random shock channel, real odors | All channels | 0.69 | 0.69 | 0.54 |
| Random shock channel, real odors | Shock channels | 0.75 | 0.72 | 0.56 |
| γ1pedc (MBON11), real odors | All channels | 1.00 | 1.00 | 1.00 |

Real odors cost little: on the same flies, the difference from random odors is within ±0.10 and not significant for any decoder at any load, except that the binomial decoder does better with real odors at 160 memories (+0.13). In the model the real panel's Kenyon-cell codes overlap only slightly more than random odors' (mean 0.126 against 0.103 of 88 active cells), though some pairs overlap strongly (propanoic and acetic acid 0.80, 4-methylcyclohexanol and phenethyl alcohol 0.75); 3-octanol and 4-methylcyclohexanol share 0.15, about half the roughly 30% reported in vivo (Hige et al. 2015). Searching only the shock channels helps a little (+0.02 to +0.06 without pre-learning weights). The large effect is the channel: MBON11 receives from 1,526 of the 1,750 Kenyon cells, so a memory there marks about 77 of the odor's 88 cells and leaves no room for confusion. The same code path with the memory routed instead to MBON22 (82% coverage, not a shock channel) also scored 1.00 at 160 memories in a 12-fly check, while MBON25 (22%) and MBON34 (10%) scored 0.58 and 0.25. So readability follows how many Kenyon cells the storing channel contacts, as in Figure 11, and the γ1pedc compartment, where aversive memory is best established, happens to be read by the most widely connected output neuron. This assumes, as Figure 19a does, that the weakening is fully visible in EM, that memories are spread evenly over the 36 channels (about 4 of 160 land in γ1pedc), and that the counts in the hemibrain reflect synapses that dopamine in γ1pedc can change.

### 9. How much of the γ1pedc mark must be visible (Figure 19c)

The figure for this result is at the [top of this page](#experiment-01-in-silico-the-short-answer).

Figure 19c repeats Figure 19b's real-odor Experiment 01 under Figure 20's graded visibility (continuous noisy weights), at η = 0.6 and 0.9 with half, three quarters or all of the weakening visible. The same 96 flies carry the trained memory either in MBON-γ1pedc>α/β (MBON11) or on a random channel, with identical background memories and microscope noise. Probability of naming the trained odor, γ1pedc / random channel:

| Visible shrink per memory (η, v) | No `W0`, 1 memory | No `W0`, 160 memories | Known `W0` (model), 160 memories | Binomial, 160 memories |
| --- | --- | --- | --- | --- |
| 90% (0.9, 1) | 1.00 / 0.82 | 1.00 / 0.76 | 1.00 / 0.91 | 1.00 / 0.68 |
| 82% (0.9, 0.75) | 1.00 / 0.70 | 1.00 / 0.64 | 1.00 / 0.85 | 1.00 / 0.66 |
| 68% (0.9, 0.5) | 1.00 / 0.51 | 0.98 / 0.47 | 1.00 / 0.80 | 0.99 / 0.63 |
| 60% (0.6, 1) | 0.98 / 0.33 | 0.86 / 0.33 | 1.00 / 0.74 | 0.99 / 0.55 |
| 50% (0.6, 0.75) | 0.69 / 0.15 | 0.50 / 0.21 | 1.00 / 0.61 | 0.94 / 0.42 |
| 37% (0.6, 0.5) | 0.07 / 0.05 | 0.09 / 0.06 | 0.96 / 0.42 | 0.80 / 0.29 |

γ1pedc beats a random channel in every cell; the paired difference is significant in all but the two no-`W0` cells at a 37% shrink. Without pre-learning weights the γ1pedc result has a sharp threshold: almost every fly is named once a pairing visibly shrinks its synapses by about 60% or more, about half to two thirds of flies at 50%, and almost none at 37%. With pre-learning weights (the model decoder, or the binomial decoder, which also compares each weight with its starting value), γ1pedc is still named in 80% to 100% of flies at a 37% shrink. In the measured range of learning strength, a shrink of 60% or more corresponds to η = 0.9 with at least half of the weakening visible, or η = 0.6 with all of it visible. So for Experiment 01 the deciding measurement at γ1pedc is whether one pairing visibly shrinks the synapses by more than about half; below that, the decoder needs a good estimate of each synapse's starting size. Why the no-`W0` decoder fails at a 37% shrink even with about 77 marked contacts has not been tested; a likely reason is that the natural spread of starting sizes within the channel is larger than one visible step (Figure 17).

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
2. **The scores are upper bounds.** The model-based decoder assumes the same learning rule that generated the data and is told what the table in [Model](#model) lists, including each candidate odor's exact KC code. Two mismatches have been tested: real pre-learning weights are not lognormal (the decoder still works), and all-or-none visibility (it fails unless told `v`). Errors in the KC code are tested in Figure 18; mismatches in the learning rule and its compartments are not yet tested.
3. **Odor codes are modelled, not measured.** Figures 10 to 21 use random odors; Figures 19b and 19c use 32 real odors whose glomerular responses come from DoOR, passed through the model's KC encoding. In the model those codes overlap less than measured ones: 3-octanol and 4-methylcyclohexanol share 15% of active KCs, against about 30% in vivo (Hige et al. 2015). Blended distractors at 30% and 50% overlap cost little (Figure 18).
4. **Learning is simplified.** Each memory weakens one output channel (randomly chosen, except the trained memory in Figures 19b and 19c), by the same factor, permanently and without noise; in the fly, dopamine in a compartment acts on every output neuron there. One pairing weakens the KC-to-MBON-γ1pedc synapse by about 90% in a living fly (Hige et al. 2015) and about 55% in an isolated brain (Yamada, Davidson & Hige 2024), so the tested `η` values span the measured range. Real depression also differs between compartments and KC types, fades within about 10 minutes at some synapses, and coexists with a slower potentiation (Yamada et al. 2024).
5. **The measurement is borrowed, and there is one animal.** The EM noise parameters come from mouse cortex, not fly. Whether the weakening is structurally visible is unknown. All results use one fly's wiring, whose "pre-learning" weights already carry that fly's own experience.

## Relation to the challenge's fly experiment

The Memory Decoding Challenge's own first proposed experiment ([Experiment 01](https://aspirationalneuroscience.org/experiments/)) is this setting. A fly learns to associate one of about 32 odors with shock. The decoder predicts each odor's KC ensemble from the connectome and looks for KC-to-MBON depression concentrated in one odor's ensemble; naming the right odor would be worth about 5 bits. The experiment lists two preconditions: the trace must be readable in a single fly, and the KC-ensemble predictions must be accurate. This benchmark puts numbers on both.

| Experiment 01 | This benchmark | Status |
| --- | --- | --- |
| Trace readable in one fly, without its pre-learning weights | Figure 16 (pre-learning weights modelled within the animal), Figures 17 and 20 (EM visibility) | Done |
| Accurate KC-ensemble predictions | Figure 18 (wrong KCs in the predicted codes) | Done |
| One odor out of about 32 (about 5 bits) | Figures 19a to 21: each trained odor ranked against 31 untrained odors | Done, with random and real odors, at full and partial visibility |
| Real odors with known glomerular responses | Figures 19b and 19c: 32 odors from DoOR | Done, at full and partial visibility |
| Memory in shock-related compartments | Figures 19b and 19c: trained memory in a PPL1-targeted channel or in γ1pedc (MBON11), at full and partial EM visibility; other memories on random channels | Partly: one channel per memory, not every output neuron of a compartment |
| Memory present at 24 hours | Depression sizes from recordings over minutes to about an hour | Not yet |

## The experiment this points to

The missing number is the structural fraction of learning-induced depression at KC-to-MBON synapses. The one structural change reported so far is a rise, not a fall, and it does not last: after paired aversive conditioning, the active-zone proteins Bruchpilot and Unc13A increase in Kenyon cells for a few hours, with lobe-specific dynamics (Turrel et al. 2022). Whether a lasting, odor-specific mark exists, and in which direction, could be measured by comparing synapse number and size (for example T-bar or active-zone size) in a well-studied compartment such as γ1pedc (Aso et al. 2014; Hige et al. 2015) between flies trained on a known odor and untrained controls. Figures 17, 20 and 19c translate that fraction into expected readability; for γ1pedc, the deciding question is whether one pairing visibly shrinks the synapses by more than about half (Figure 19c).

## Related work

Reconstructing stored patterns from synaptic connectivity has been studied theoretically in recurrent attractor networks (Goldt et al. 2023). This project asks the same kind of question for a feedforward circuit where the storage site and learning rule are known, on real wiring, with an explicit EM measurement model. On the measurement side, Bartol et al. (2015) estimated that synapse size in rat hippocampus distinguishes about 26 strength levels, and Dorkenwald et al. (2022) found that cortical synapse sizes fall into two states plus noise, which is the basis of this project's EM model.

## How this was built

- Python (NumPy, SciPy) with 183 tests (`pytest`). When a figure reuses an earlier condition, its script checks that it reproduces the earlier numbers exactly (to 1e-9).
- [docs/decision_log.md](docs/decision_log.md) records every modelling choice, run and result with its date; corrections are added as new rows rather than by editing old ones.
- From Figure 12 on, a prediction with six checkable parts was written into the decision log before each run and scored afterwards: 3, 5, 4, 1, 2, 6, 6, 4, 6 and 3 of 6 parts right for Figures 12 to 21, then 2 for Figure 19b and 5 for Figure 19c. The Figure 16 prediction was logged after its sweep had started, the Figure 17 prediction after seeing one seed's fitted step sizes, and two parts of the Figure 18 prediction after an independent review had reported numbers for the same cells.
- Before release, an independent AI review of the code and claims found one bug (a shared random stream in Figure 13) and three overstated claims; all were fixed and logged.
- The project was built with AI assistance. Claude (Anthropic) helped design the experiments, wrote the logged predictions, and helped interpret the results and draft this README. Coding agents in the Cursor editor wrote most of the code from written specifications. I chose the direction, reviewed every plan and result, ran every experiment and kept the record.

## Data and attribution

Wiring comes from the hemibrain connectome v1.2.1 (FlyEM, Janelia Research Campus, with Google Research), accessed through neuPrint. The hemibrain data are licensed under CC-BY 4.0; data/hemibrain_kc_mbon.npz and the other wiring files in data/ are derived from it. If you use them, cite: Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443. https://doi.org/10.7554/eLife.57443

Olfactory receptor responses come from DoOR.data (https://github.com/ropensci/DoOR.data, commit db323a496577c4b4a72b5c2fcd1859e07521ffb5), licensed under CC BY-SA 4.0. data/door_panel_32.csv is derived from it (SFR-subtracted, clipped at 0, receptors averaged within a glomerulus). If you use it, cite: Münch, D. & Galizia, C. G. (2016). DoOR 2.0 — Comprehensive Mapping of Drosophila melanogaster Odorant Responses. Scientific Reports 6:21841. https://doi.org/10.1038/srep21841

Fetching the data yourself requires a neuPrint account; scripts read the token from the NEUPRINT_TOKEN environment variable and never store it.

## How to run

```bash
pip install -e .
pytest
```

`pip install -e ".[dev]"` if you want pytest installed via the project's optional deps. The wiring files are already in `data/`, so the two fetch scripts are only needed to download them again.

Figures 10 to 20 (current model). Run them in this order, because later summaries and identity checks read earlier results. Times are from one Windows desktop PC.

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
python scripts/fig18_robustness.py              # about 8 minutes; checks itself against results/fig16_auc.csv
python scripts/fig18_summary.py
python scripts/fig19_identification.py          # about 10 minutes; checks itself against Figure 18
python scripts/fig19_summary.py
python scripts/fig20_visibility_identification.py  # about 1 hour 40 minutes; checks itself against Figure 17
python scripts/fig20_summary.py
python scripts/fig21_told_step.py              # about 1 hour 45 minutes; checks itself against Figure 20
python scripts/fig21_summary.py
python scripts/fetch_door.py                   # downloads DoOR.data at a pinned commit; checks file hashes
python scripts/door_odors.py --write-panel     # rebuilds data/door_panel_32.csv
python scripts/fig19b_real_odors.py            # about 15 minutes
python scripts/fig19b_summary.py
python scripts/fig19c_y1pedc_visibility.py     # about 2.5 hours
python scripts/fig19c_summary.py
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

- k-WTA breaks ties by preferring higher KC index; harmless with continuous random odors, but binary odors or integer inputs would bias which KCs are active. Six of the 32 real odors (Figures 19b and 19c) have an exact tie at the 88th KC, so their codes depend on this rule.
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
- [x] Robustness to wrong KC codes and to similar distractors (Figure 18)
- [x] The challenge's fly experiment: 1 of 32 odors, reported in bits (Figure 19a, random odors)
- [x] 1 of 32 with partial EM visibility (Figure 20)
- [x] Give the decoder the expected visible step (Figure 21)
- [x] Real odors from measured glomerular responses (Figure 19b)
- [x] γ1pedc at partial EM visibility (Figure 19c)
- [ ] Figure 17 at the strong end of the measured η (about 0.9)
- [ ] Route memories to real compartments (DAN-to-compartment map); Figure 19b routes the trained memory only, one channel per memory
- [ ] Model-mismatch tests: compartment-specific η and lifetime, recovery, potentiation, noisy learning
- [ ] Species-average priors from several fly connectomes (KCs cannot be matched one-to-one across flies)
- [ ] Preprint

## References

- Aso, Y., Hattori, D., Yu, Y., et al. (2014). The neuronal architecture of the mushroom body provides a logic for associative learning. eLife 3:e04577.
- Aspirational Neuroscience. Experiments that would win: Experiment 01, Drosophila mushroom body. https://aspirationalneuroscience.org/experiments/ (accessed 2026-11-23).
- Bartol, T. M., Bromer, C., Kinney, J., et al. (2015). Nanoconnectomic upper bound on the variability of synaptic plasticity. eLife 4:e10778.
- Dorkenwald, S., et al. (2022). Binary and analog variation of synapses between cortical pyramidal neurons. eLife 11:e76120.
- Goldt, S., Krzakala, F., Zdeborová, L., & Brunel, N. (2023). Bayesian reconstruction of memories stored in neural networks from their connectivity. PLoS Computational Biology 19(1):e1010813.
- Hige, T., Aso, Y., Modi, M. N., Rubin, G. M., & Turner, G. C. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in Drosophila. Neuron 88:985–998.
- Li, F., Lindsey, J. W., Marin, E. C., et al. (2020). The connectome of the adult Drosophila mushroom body provides insights into function. eLife 9:e62576.
- Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443.
- Turrel, O., Ramesh, N., Escher, M. J. F., et al. (2022). Transient active zone remodeling in the Drosophila mushroom body supports memory. Current Biology.
- Yamada, D., Davidson, A. M., & Hige, T. (2024). Cyclic nucleotide-induced bidirectional long-term synaptic plasticity in Drosophila mushroom body. Journal of Physiology 602:2019–2045.
