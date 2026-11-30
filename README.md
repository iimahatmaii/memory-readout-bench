# memory-readout-bench

**Can a learned memory be read from a static wiring diagram?** This repository is a simulation benchmark for that question, built on the fruit fly mushroom body with real connectome wiring. I simulate dopamine-gated learning on the hemibrain's Kenyon-cell-to-output-neuron synapses, degrade the weights the way electron microscopy (EM) would, and measure how well decoders can tell which odor the simulated fly learned. The setting is the Memory Decoding Challenge's own proposed fly experiment, [Experiment 01](https://aspirationalneuroscience.org/experiments/): train a fly to associate one of about 32 odors with shock, then name that odor from its connectome ([how the benchmark maps onto it](#relation-to-the-challenges-fly-experiment)).

**What this is for.** This is a design-and-sizing study for Experiment 01, not a decoding result from real tissue. Before anyone trains, fixes and images flies, it asks which compartment to read, what must be measured first and how many flies a blind decode would need. Every answer is known by construction, so the decoders can be scored exactly; the price is that realism is bounded by the model, whose measured inputs and free choices are listed under [Model](#model). Had the answer at realistic settings been "no", that would have counted against the experiment.

## Experiment 01 in silico: the short answer

Experiment 01 reads a fly 24 hours after training. The best-documented 24-hour aversive trace is in the α3 compartment; γ1pedc, which reads best in this model, holds a short-term memory (Aso & Rubin 2016; Huang et al. 2024). In this model, a memory in α3 can be named out of 32 real odors in almost every fly if **the training visibly shrinks the trained synapses in EM by about 80% or more**; the short-term γ1pedc memory has the same threshold. That threshold belongs to this decoder more than to the circuit: lacking each synapse's pre-learning size, it models those sizes as lognormal and reads the real pile of single-synapse contacts as learning (result 6, Figure 22). Given the exact pre-learning sizes, an ideal that no real connectome provides, an α3 memory is named in at least 96% of flies down to a 50% shrink, and in 79% to 90% at 37%. Telling the decoder the visible step helps, but only partly, and has been tested on random channels only (Figure 21). For α3 the shrink stands for the visible depression after a whole repeated-training session. Whether learning leaves a structural change of any size at these synapses has not been measured; that is the experiment this benchmark points to ([below](#the-experiment-this-points-to)).

![Figure 19e: naming a real odor out of 32 against the visible shrink per memory, α3 and α2sc versus γ1pedc](figures/fig19e_a3_visibility.png)

*Figure 19e.* Probability of naming the trained odor out of 32 (right axis: bits; 5 bits means always right) against how much the training visibly shrinks a synapse in EM, for three decoders. Blue: memory in α3 (MBON14); purple, dash-dot: α2sc (MBON18); orange, dashed: γ1pedc (MBON11, from Figure 19c), on the same flies. Filled circles: a fly with no other memories; open squares: 160 memories in all. Real odors, noisy synapse sizes, 96 flies per point; error bars are 95% Wilson intervals.

What decides the answer:

1. **Where the memory is stored, and how long it lasts.** After one pairing, a γ1pedc memory has largely faded by the next day, and ten spaced pairings leave only a small one-day memory; an α3 memory needs repeated training and is then still there one and four days later (Aso & Rubin 2016). In living flies trained with shock, the depression of MBON-γ1pedc>α/β's responses to the trained odor is gone within an hour, while MBON-α3's lasts more than 24 hours (Huang et al. 2024). Within the model, readability follows how many Kenyon cells the storing output neuron contacts. MBON11 (γ1pedc) contacts 1,526 of the 1,750 Kenyon cells, the most of any channel, and a real odor marks 63 to 79 of its contacts; with the weakening fully visible, a γ1pedc memory was named in all 96 flies at every load, against 72% (one memory) and 51% (160) on a random channel (Figure 19b). A 12-fly check with the memory on MBON22, a non-shock channel with 82% coverage, gave the same perfect score, so the advantage is coverage, not the compartment's identity. MBON14 (α3) contacts 814 Kenyon cells (46.5%), and a real odor marks 32 to 69 of its contacts (about 50 for a typical odor, against about 75 on MBON11); an α3 memory reads almost as well as a γ1pedc one, a little worse at middle shrinks (result 10). For γ1pedc, 40% of MBON11's Kenyon-cell synapses lie in the pedunculus, where dopamine-induced weakening at synapses from α/β Kenyon cells recovered within about 10 minutes in isolated brains (Yamada, Davidson & Hige 2024; result 8).
2. **Whether the pre-learning weights, or the visible step, are known.** A decoder given each synapse's exact starting size names an α3 memory in at least 96% of flies at every visible shrink down to 50%, and in 90% (no other memories) or 79% (160 in all) at 37% (Figure 19e); a γ1pedc memory, in at least 92% of flies down to 37% (Figure 19c). Without starting sizes, in a fly with no other memories it names an α3 memory only when the training visibly shrinks the synapses by about 80% or more (every fly at 82% and 90%, 45% at 68%, 6% at 60%); with 160 memories in all, 85% at 68% and 50% at 60%. For γ1pedc the same figures are 58% and 12% with no other memories, and 92% and 72% with 160. The decoder without starting sizes misjudges the size of the visible step (result 6), and telling it the true step lifts a one-memory fly on a random channel from 11% to 48% at a 60% shrink (Figure 21). No real experiment can measure a trained fly's own starting sizes: Kenyon cells cannot be matched one-to-one between flies, so untrained flies give only per-type statistics. An experiment could, however, measure the visible step in calibration flies trained on a known odor ([below](#the-experiment-this-points-to)).
3. **How much of the weakening is visible in EM.** One pairing weakens KC-to-MBON-γ1pedc synapses by about 55% to 90% in recordings (Hige et al. 2015; Yamada, Davidson & Hige 2024); there a visible shrink of 80% or more needs strong learning (`η = 0.9`) with at least about 70% of it visible, and at `η = 0.6` even full visibility gives 60%. For α3 the relevant number is the depression after a whole spaced-training session, and its size at the synapse has not been measured: Huang et al. (2024) recorded MBON-α3's odor responses, not synapse sizes.

What matters less than expected: real odors cost nothing detectable compared with random ones (Figure 19b; paired 95% intervals about ±0.1); similar distractor odors cost little, and 10% wrong Kenyon cells in the predicted odor codes cost little if the decoder tolerates a few mismatches (Figure 18).

Four questions such a proposal has to answer, for this benchmark:

- **The memory:** one odor out of 32, paired with shock, in one fly.
- **Decoding:** naming that odor from the fly's static wiring and synapse sizes alone, without recording its activity.
- **Why it is non-trivial:** the trained odor is arbitrary and specific to the fly; it is one of 32 (5 bits); the decoding is blind; the fly's pre-learning synapse sizes are unknown; and because Kenyon cells cannot be matched between flies, each odor's Kenyon-cell code has to be read from that fly's own wiring. The trace is read in the output compartments, at KC-to-MBON synapses. A structural change in the calyx, where input from each glomerulus can be identified directly, would show only which input channel's gain was raised (Experiment 01 page, on Baltruschat et al. 2021).
- **How many memories:** one trained odor, in a fly carrying up to 640 memories in all.

**Status:** work in progress; simulation only; not peer reviewed. The decoders share the model's assumptions and are given each candidate odor's Kenyon-cell code, so their scores are upper bounds. Each memory weakens a single output channel, and all results use one fly's wiring (see [What this does not show](#what-this-does-not-show)). An outside review in November 2026 found a bug in how the model-based decoders fit their parameters; Figures 16, 17, 18, 19a, 19c, 20 and 21 were rerun after the fix, and this page reports the corrected numbers ([How this was built](#how-this-was-built)). The main results below are numbered in the order they were run; results 8 to 10 are the short answer above.

## The task

Each run simulates one fly:

1. The fly learns `K` odors (`K` = 80 to 640 in Figures 10 to 18; 1 to 640 in Figures 19a to 21). Each learned odor weakens the synapses from its active Kenyon cells (KCs) onto one output channel.
2. The decoder receives the input wiring, the KC-to-output synapse weights after learning (exact, or degraded as EM would degrade them), and an unlabelled list of `2K` candidate odors: the `K` learned ones and `K` distractors that were never learned.
3. It scores every candidate. Performance is the conditioned AUC: the probability that a randomly chosen learned odor scores higher than a randomly chosen distractor (0.5 = chance, 1 = perfect). Decoders also name the channel each odor was learned in.

Results are means over 50 independent runs (seeds) per condition (Figure 17: 20, or 10 for its model-based decoders at `η` = 0.5 and 0.7; Figure 18: 20), and decoders are compared on the same runs. From Figure 19a on, the task is the challenge's own: each trained odor is ranked against 31 untrained odors and scored as the probability of naming it, and in bits, on flies not used to design the decoders (seeds 5000 onward, shared with Figure 18; Figures 19b, 19c and 19e: 96 flies, seeds 6000 onward).

This is a recognition task (is this odor stored?), not recall (what is stored?), because the decoder is given the candidates. It is also the form of the challenge's own fly experiment ([below](#relation-to-the-challenges-fly-experiment)), where the decoder picks the trained odor from a list of about 32. Early experiments without a candidate list are in [docs/early_results.md](docs/early_results.md).

Why 80 to 640 memories? A lab fly is trained on one or two odors, but its synapses also carry an unknown history of everything else it has learned. `K` stands in for that background and maps how readability degrades with load.

## Model

- **Input wiring.** Real hemibrain v1.2.1 wiring from 113 uniglomerular projection neurons (PNs, 55 glomeruli) to 1,750 KCs. The other 169 of 1,919 KCs have no PN input at 3 or more synapses and are dropped. Each KC averages its PN inputs (degree normalization), and the 5% most driven KCs fire (k-winners-take-all, 88 KCs per odor), a stand-in for APL inhibition.
- **Odors.** One Uniform[0, 1) value per glomerulus, shared by that glomerulus's PNs. Two random odors share about 10% of their active KCs. Figures 19b, 19c and 19e use 32 real odors instead, from measured receptor responses (DoOR; see [Data and attribution](#data-and-attribution)); in the model their codes share 12.6% of active KCs on average.
- **Output wiring.** Real hemibrain KC-to-MBON synapse counts, grouped into 36 MBON-type channels (71 cells; types as in Li et al. 2020), used as the pre-learning weights `W0`.
- **Learning.** Each memory picks one channel at random (in Figures 19b, 19c and 19e the trained memory goes to a shock compartment instead) and multiplies the weights of the odor's active KCs in that channel by `(1 − η)`. After `K` memories `W = W0 · (1 − η)^h`, where `h` counts the memories that weakened that synapse. The default is `η = 0.8`; values from 0.5 to 0.95 are tested.
- **Measurement.** The decoder sees exact weights or a noisy EM readout of them, in one of two forms: **noisy labels**, where each synapse reads as either weakened (0.2 of its starting size; in the noise-free labels of Figures 15 and 16, `1 − η` of it) or unchanged, and **noisy sizes**, where it reads at its actual size. The label results in Figures 15, 16, 18, 19a and 19b use the first form; Figures 17, 19c, 19e, 20 and 21 use the second. Both add lognormal size noise (`σ = 0.52`, "typical", or `σ = 1.04`, "heavy") and leave some contacts unmarked (11% or 22%, from EM miss rates): an unmarked contact reads at its exact pre-learning size. In real EM a missed synapse would instead lower a contact's count, which looks like learning; that version is untested and is probably harder for the decoder without pre-learning sizes. The typical values come from EM of mouse cortex (Dorkenwald et al. 2022); heavy is twice typical. Figure 17 adds a visibility `v`: the fraction of the weakening that shows up as a change in size.
- **Decoders.** Two simple ones: the fractional drop in an odor's drive into each channel, and a binomial test of how many of the odor's synapses look weakened. And a model-based one: the likelihood ratio of "learned in this channel" against "not learned", from a model of the hidden hit counts `h`, with per-KC firing rates and, when the pre-learning weights are unknown, a per-channel lognormal model of them fitted by expectation–maximization. A tolerant version (Figure 18) caps how much one unweakened synapse can count against an odor.

**What is measured and what is assumed.**

| From measurements | Assumed or swept |
| --- | --- |
| PN-to-KC and KC-to-MBON synapse counts (hemibrain v1.2.1) | Learning rule `W = W0 · (1 − η)^h`, one output channel per memory |
| Glomerular responses of 32 real odors (DoOR) | Kenyon-cell codes: degree normalization and 5% k-winners-take-all |
| Depression per pairing, about 55% to 90% at γ1pedc (Hige et al. 2015; Yamada, Davidson & Hige 2024) | Visible fraction `v` (swept from 0 to 1); for α3, the step after repeated training (swept) |
| EM size noise (`σ = 0.52`, natural log) and about 11% unmarked contacts (Dorkenwald et al. 2022) | Background memories `K` (1 to 640) |
| Shock compartments (Aso et al. 2014); which hold short- and long-term memory (Aso & Rubin 2016; Huang et al. 2024) | No recovery, consolidation or potentiation; the trace at fixation equals the trace after learning |

The real synapse-count distribution changes the answer. With pre-learning sizes redrawn from a lognormal of the same mean and spread, the decoder without them names a γ1pedc memory at a 60% shrink in 10 of 10 flies; with the real sizes, in 2 of 10 (result 6).

**What each decoder is told.** All decoders get the true input wiring, so they compute each candidate odor's exact KC code (real KC responses vary from trial to trial; Figure 18 tests wrong codes), and they know which KC–MBON pairs are connected.

| Decoder | Pre-learning weights | Also told |
| --- | --- | --- |
| Fractional, binomial | True `W0`, or each channel's median observed weight | Binomial: a synapse counts as weakened below half of `W0` |
| Model-based, `W0` known | True `W0` | The learning rule and `η`; the measurement's noise level and dropout rate; per-KC firing rates estimated from the model's own odor distribution (where stated); in Figure 21, optionally the size of the visible step |
| Model-based, `W0` unknown | A lognormal per channel, fitted to the observed weights | The learning rule; the dropout rate; on labels, the size of a weakened label (0.2 of the starting size); on sizes the step is fitted (in Figure 21, optionally told); per-KC firing rates as above |

## Main results

### 1. The information is there, and simple decoders leave most of it unused (Figure 15)

![Figure 15: likelihood decoder](figures/fig15_likelihood.png)

With exact weights and known pre-learning weights (`η = 0.8`), the model-based decoder scores 0.999 at 80 memories and 0.937 at 640, or 0.979 at 640 with per-KC firing rates (Figure 16). The binomial and fractional decoders score 0.735 and 0.574 at 640. Most of the gain comes from one constraint: a learned odor must have every one of its synapses in its channel weakened, so a single untouched synapse is strong evidence against it. Under heavy noise the Figure 15 decoder loses its advantage at high load (0.584, the same as the binomial decoder, at 640 memories); with per-KC firing rates (Figure 16) it keeps a small one (0.641).

### 2. Pre-learning weights can be modelled instead of known (Figure 16)

![Figure 16: reading memories without the pre-learning weights](figures/fig16_no_baseline.png)

Without pre-learning weights, on noisy labels with typical noise, the model-based decoder scores 0.931 at 80 memories and 0.725 at 640. Given the true pre-learning weights, the same decoder scores 0.993 and 0.834, so not knowing them costs about 0.06 to 0.11 AUC. These label results assume every weakened synapse looks clearly smaller in EM (0.2 of its starting size) whatever `η` is; Figure 17 shows what happens when less of the weakening is visible. Plugging in each channel's median weight instead is brittle (0.56 at 80 memories, `η = 0.6`, noise-free labels). Giving the decoder the true lognormal parameters of this fly's pre-learning weights, instead of fitting them, helps a little under noise (+0.01 to +0.03) and can hurt on exact sizes at weak depression (down to −0.05), because real synapse counts are not lognormal (median Kolmogorov–Smirnov statistic 0.174 across the 36 channels). That mismatch matters much more when only part of the weakening is visible (results 6, 7 and 9).

![Figure 16b: by depression strength](figures/fig16_eta.png)

How much the missing pre-learning weights cost depends on the depression strength: on noise-free labels at 80 memories the model-based decoder scores 0.990 at `η = 0.95` and 0.886 at `η = 0.6`.

### 3. Readability depends on how visible the weakening is in EM (Figure 17)

![Figure 17: how visible must depression be in EM](figures/fig17_visibility.png)

Model-based decoder, graded visibility (every weakened synapse looks partly smaller), `η = 0.6` (the weak end of the measured range), 160 memories:

| Visible fraction `v` | Exact sizes, known `W0` | Noisy sizes, known `W0` | Noisy sizes, unknown `W0` |
| --- | --- | --- | --- |
| 1 | 0.999 | 0.963 | 0.811 |
| 0.5 | 0.999 | 0.833 | 0.547 |
| 0.25 | 0.999 | 0.648 | 0.498 |

With exact sizes and known pre-learning weights, any visible change suffices. Without the pre-learning weights, even exact sizes fall from 0.935 at full visibility to 0.577 at half, and with noisy sizes the decoder is at chance at a quarter, because a small visible step cannot be told apart from the natural spread of synapse sizes. In the all-or-none form (each weakening leaves a full mark or none), a decoder that assumes every memory leaves a mark fails with exact sizes and known `W0` at half visibility (0.519), while one told `v` scores 0.949. (At `v = 0` nothing is visible; the model-based scores there are set to chance, 0.5, rather than computed.)

### 4. Wrong Kenyon cells and similar odors: a tolerant decoder holds up (Figure 18)

![Figure 18: robustness to wrong KC codes and similar odors](figures/fig18_robustness.png)

A real decoder must predict each candidate odor's KC code from the wiring, and real KC responses vary. Figure 18 swaps a fraction ε of each candidate's 88 active KCs for wrong ones (every decoder gets the same wrong codes), and separately makes each distractor share 30% or 50% of its KCs with a learned odor. It uses a fresh block of runs (seeds 5000 to 5019, `η = 0.8`). AUC at 160 memories:

| Condition | ε = 0 | 0.05 | 0.10 | 0.20 |
| --- | --- | --- | --- | --- |
| Exact sizes, known `W0`: model-based | 1.000 | 0.941 | 0.809 | 0.659 |
| Exact sizes, known `W0`: model-based, tolerant | 0.998 | 0.995 | 0.990 | 0.963 |
| Exact sizes, known `W0`: binomial | 0.906 | 0.898 | 0.886 | 0.867 |
| Noisy labels, known `W0`: model-based | 0.982 | 0.973 | 0.955 | 0.903 |
| Noisy labels, unknown `W0`: model-based | 0.900 | 0.888 | 0.869 | 0.813 |

On exact sizes the standard model-based decoder is fragile: it treats one untouched synapse as near-proof that an odor was not learned, so a few wrong cells sink a learned odor, and at 10% wrong cells it falls below the binomial decoder. Capping how much one synapse can count against an odor (a log-likelihood floor of log 0.05 instead of log 10⁻¹²) removes most of that loss and costs little when the code is right (0.998 against 1.000 at 160 memories, 0.941 against 0.980 at 640). With noisy labels the decoder already expects odd-looking synapses: the cap changes nothing with known `W0` (and lowers the decoder without `W0` by 0.01 to 0.03), and 10% wrong cells cost about 0.03. Similar distractors cost little: with noisy labels and known `W0`, 0.982, 0.981 and 0.953 at about 10%, 30% and 50% overlap. These distractors are blends of a random odor and a learned one, a stand-in for real odor pairs; blending lowers their active Kenyon cells' average firing rate by about 5%.

### 5. Naming the trained odor out of 32, as in the challenge's Experiment 01 (Figure 19a)

![Figure 19a: naming the trained odor out of 32](figures/fig19_identification.png)

Each learned odor is treated in turn as the one the fly was trained on and ranked against the same 31 untrained odors. The fly's other memories are unknown background, and the decoder is not told which channel holds the memory. Chance is 1/32; always right is worth 5 bits (bits assume that wrong answers are spread evenly over the other 31 odors). Probability of naming the right odor (bits in brackets), `η = 0.8`:

| Readout and decoder | 1 memory | 20 | 160 | 640 |
| --- | --- | --- | --- | --- |
| Exact sizes, known `W0`, model-based | 1.000 (5.0) | 1.000 (5.0) | 0.981 (4.8) | 0.817 (3.4) |
| Noisy labels, known `W0`, model-based | 0.985 (4.8) | 0.990 (4.9) | 0.876 (3.8) | 0.419 (1.1) |
| Noisy labels, unknown `W0`, model-based | 0.810 (3.4) | 0.828 (3.5) | 0.630 (2.2) | 0.260 (0.5) |
| Same, with 10% wrong KCs | 0.770 (3.1) | 0.770 (3.1) | 0.521 (1.6) | 0.171 (0.2) |

Naming one odor out of 32 is much harder than AUC suggests, because the trained odor must beat all 31 others: the realistic decoder (last two rows) has AUC 0.900 at 160 memories but names the right odor 63% of the time. For a fly with few other memories it is right about 80% of the time. How many flies would the real experiment need? Each fly is decoded on its own: the decoder names that fly's trained odor from that fly's connectome, so one fly carries at most 5 bits. More flies make the demonstration more convincing; they do not pool evidence about one memory. A decoder that names the right odor with probability `p` in each fly beats guessing (1/32) at p < 0.001 with 80% power in as few as 2 flies if `p` is at least 0.90, 4 if at least 0.79, 5 if at least 0.68, 6 if at least 0.59, 7 if at least 0.52, 10 if at least 0.49 and 19 if at least 0.33 (one-sided exact binomial test; `scripts/fly_power.py`). The test is discrete, so one more fly can lower the power (at `p` = 0.91, 3 flies give 75% against 83% for 2); these are the smallest numbers that work. For the realistic decoder here that means about 4 flies with few other memories and 6 with 160. The counts assume that each fly's trained odor is drawn at random and that the decoding is blind; a decoder's bias toward particular odors should be checked on untrained flies. The `flies_for_p001` column in the results summaries uses an older, optimistic rule and is superseded by these counts. These numbers assume that the weakening is fully visible in EM (`v = 1`) and use random odors; Figure 17 shows how fast readability falls when less of the weakening is visible. With 20 or more memories, trials within one fly share the fly and the odor panel, so the error bars in the figure are too narrow; the 1-memory column uses 200 separate flies.

### 6. Naming the trained odor when only part of the weakening is visible (Figure 20)

![Figure 20: naming the trained odor out of 32 vs EM visibility](figures/fig20_visibility_identification.png)

Figure 20 repeats the 1-of-32 test of Figure 19a with noisy sizes when only a fraction `v` of each memory's weakening shows up as a smaller synapse (graded visibility, as in Figure 17), at the two ends of the measured learning strength (`η = 0.6` and `0.9`). Probability of naming the right odor:

| `η` | `v` | Visible shrink per memory | No `W0`, 1 memory | No `W0`, 160 memories | Known `W0`, 160 memories |
| --- | --- | --- | --- | --- | --- |
| 0.9 | 1 | 90% | 0.950 | 0.876 | 0.924 |
| 0.9 | 0.5 | 68% | 0.400 | 0.580 | 0.838 |
| 0.9 | 0.25 | 44% | 0.068 | 0.082 | 0.532 |
| 0.6 | 1 | 60% | 0.107 | 0.401 | 0.774 |
| 0.6 | 0.5 | 37% | 0.068 | 0.041 | 0.413 |
| 0.6 | 0.25 | 20% | 0.048 | 0.031 | 0.168 |

Under graded visibility, strength and visibility combine by construction into one number, the visible shrink per memory, `1 − (1 − η)^v`. Without pre-learning weights, a fly with one memory is named almost always at a 90% shrink, 40% of the time at two thirds and rarely at 60% or less; with 160 memories the decoder does better at middle shrinks (0.58 at 68%, 0.40 at 60%). Knowing the pre-learning weights matters most there.

The reason is the visible step. With known pre-learning weights the fitted step is close to the truth with 160 memories (0.10 for a true 0.10 at `η = 0.9`, `v = 1`; 0.39 for 0.40 at `η = 0.6`, `v = 1`) and at a 90% shrink with one memory (0.12), but with one memory at smaller shrinks it leans toward no change (0.63 for a true 0.40 at a 60% shrink); the ranking hardly suffers (result 7). Without them it fits about 0.12 with one memory whatever the true step, from 0.10 to 0.80; with 160 memories it fits 0.10 to 0.26, close to the truth only when the true step is 0.18 or less. Real synapse counts are not shaped like a lognormal. On MBON11 they form a tight bulk (median 13 synapses, mostly 8 to 30) plus a separate pile of 81 single-synapse contacts, where a lognormal with the same mean and spread expects about 14; log counts are skewed toward small values in 28 of the 36 channels (median skewness −1.17). (The number of contacts with 1 to 4 synapses, 202, is close to what such a lognormal predicts, about 220; the difference is that real ones sit at 1, far below the bulk.) A single synapse beside a typical 13 looks like a synapse that one memory shrank to about a tenth of its size, so the decoder explains that pile as learning (Figure 22). A check on 10 Figure 19c flies with one memory in γ1pedc (`scripts/check_weak_contact_tail.py`) supports this: with the real starting sizes the decoder fits a step of about 0.12 even when nothing is visible, while with starting sizes redrawn from a lognormal of the same mean and spread it fits about 0.5 and names the trained odor in 10 of 10 flies at a 60% shrink, against 2 of 10 with the real sizes. So for a lightly trained fly the step may need to be measured separately and given to the decoder; Figure 21 tests this. The fly experiment's planners would therefore need two numbers: the learning strength in the compartment they read, and how much of it is structural.

![Figure 22: why the decoder without pre-learning sizes needs a large visible shrink](figures/fig22_weak_contacts.png)

*Figure 22.* Why the decoder without pre-learning sizes needs about an 80% visible shrink (γ1pedc, one memory, real odors, noisy sizes; no new simulation). (a) MBON11's real starting sizes: a tight bulk plus 81 single-synapse contacts, against about 14 for a lognormal with the same mean and spread. (b) With real sizes the fitted step stays near 0.12 at every shrink, including none. (c) The same 10 flies, named at a 60% shrink in 2 of 10 with real sizes and 10 of 10 with redrawn ones (`scripts/fig22_weak_contacts.py`, from `results/check_weak_contact_tail.csv`).

### 7. Telling the decoder the visible step (Figure 21)

![Figure 21: naming the trained odor out of 32 when the decoder is told the visible step](figures/fig21_told_step.png)

Figure 21 uses the same flies, the same 31-odor panel and the same noisy sizes as Figure 20, and scores each fly three ways: the decoder fits the visible step `r` from the fly's own synapses (Figure 20's decoders, reproduced exactly), it is told the true visible step `(1 − η)^v`, or it is told the physiological step `1 − η`, as an experimenter would who assumes every pairing is fully visible in EM. It still fits everything else. Probability of naming the right odor for a fly with one memory:

| `η` | `v` | Visible shrink per memory | Known `W0`: fitted / told true / told `1 − η` | No `W0`: fitted / told true / told `1 − η` |
| --- | --- | --- | --- | --- |
| 0.9 | 1 | 90% | 0.98 / 1.00 / 1.00 | 0.95 / 0.95 / 0.95 |
| 0.9 | 0.75 | 82% | 0.96 / 0.99 / 0.99 | 0.84 / 0.84 / 0.83 |
| 0.9 | 0.5 | 68% | 0.93 / 0.96 / 0.60 | 0.40 / 0.64 / 0.26 |
| 0.6 | 1 | 60% | 0.91 / 0.93 / 0.93 | 0.11 / 0.48 / 0.48 |
| 0.6 | 0.75 | 50% | 0.83 / 0.87 / 0.81 | 0.08 / 0.30 / 0.22 |
| 0.6 | 0.5 | 37% | 0.59 / 0.67 / 0.24 | 0.07 / 0.13 / 0.07 |

(At `v = 1` the true step and `1 − η` are the same number.) With known pre-learning weights, fitting the step is nearly as good as being told it (0.02 to 0.08 lower), and a lightly trained fly is named almost always once the shrink reaches about two thirds. Without pre-learning weights, being told the true step helps a lot at middle shrinks (from 0.40 to 0.64 at 68%, 0.11 to 0.48 at 60%, 0.08 to 0.30 at 50%): there the decoder is limited by the step it fits, not only by not knowing each synapse's starting size. Telling the decoder too large a shrink is worse than letting it fit: assuming the full physiological step when only half of it is visible drops a one-memory fly from 0.93 to 0.60 with known `W0` and from 0.40 to 0.26 without it at `η = 0.9`. Overstating the step's logarithm by a third (`v = 0.75`) costs little (at most 0.08 against the true step). Understating the shrink was not tested. With 160 memories, telling the true step adds at most 0.05 with known `W0` and up to 0.12 without it, at shrinks of 68% or less. For the fly experiment, the size of the visible step is worth measuring in calibration flies trained on a known odor ([below](#the-experiment-this-points-to)), but an assumed shrink that is too large does harm.

### 8. Real odors and shock compartments (Figure 19b)

![Figure 19b: naming a real odor out of 32, by where the memory is stored](figures/fig19b_real_odors.png)

Figure 19b runs Experiment 01 with 32 real odors: their glomerular response patterns come from DoOR, the consensus database of measured receptor responses, and include benzaldehyde, 3-octanol and 4-methylcyclohexanol. The trained memory goes to a random channel, to a random shock channel (the 21 of 36 channel types whose dendrites lie in compartments targeted by PPL1 dopamine neurons; Aso et al. 2014), or to MBON-γ1pedc>α/β (MBON11), the best-studied shock compartment. The shock channels are MBON11, 12, 13, 14, 15, 15-like, 16, 17, 17-like, 18, 19, 20, 23, 25, 28, 30, 31, 32, 33, 34 and 35; apart from MBON11 (87%), they contact 10% to 54% of Kenyon cells. The decoder searches all 36 channels or only the shock channels. Settings follow Figure 19a's realistic case (η = 0.8, noisy labels, weakening fully visible); 96 flies per load, one trial each. The fly's other memories use random odors in every condition; only the trained odor and its 31 alternatives are real. Probability of naming the trained odor, without pre-learning weights:

| Memory stored in | Decoder searches | 1 memory | 20 memories | 160 memories |
| --- | --- | --- | --- | --- |
| Random channel, random odors | All channels | 0.78 | 0.81 | 0.51 |
| Random channel, real odors | All channels | 0.72 | 0.79 | 0.51 |
| Random shock channel, real odors | All channels | 0.69 | 0.69 | 0.54 |
| Random shock channel, real odors | Shock channels | 0.75 | 0.72 | 0.56 |
| γ1pedc (MBON11), real odors | All channels | 1.00 | 1.00 | 1.00 |

Real odors cost little: on the same flies, the difference from random odors is within ±0.10 and not significant for any decoder at any load, except that the binomial decoder does better with real odors at 160 memories (+0.13). In the model the real panel's Kenyon-cell codes overlap only slightly more than random odors' (mean 0.126 against 0.103 of 88 active cells), though some pairs overlap strongly (propanoic and acetic acid 0.80, 4-methylcyclohexanol and phenethyl alcohol 0.75); 3-octanol and 4-methylcyclohexanol share 0.15, about half the roughly 30% reported in vivo (Hige et al. 2015). Searching only the shock channels helps a little (+0.02 to +0.06 without pre-learning weights). The large effect is the channel: MBON11 receives from 1,526 of the 1,750 Kenyon cells, so a memory there marks about 77 of the odor's 88 cells and leaves no room for confusion. The same code path with the memory routed instead to MBON22 (82% coverage, not a shock channel) also scored 1.00 at 160 memories in a 12-fly check, while MBON25 (22%) and MBON34 (10%) scored 0.58 and 0.25. So readability follows how many Kenyon cells the storing channel contacts, as in Figure 11, and the γ1pedc compartment, where aversive memory is best established, happens to be read by the most widely connected output neuron.

This assumes, as Figure 19a does, that the weakening is fully visible in EM, that memories are spread evenly over the 36 channels (about 4 of 160 land in γ1pedc), and that every hemibrain contact onto MBON11 can keep the mark. The last assumption is the weakest. 40% of MBON11's Kenyon-cell synapses (8,410 of 21,177) lie in the pedunculus, mostly from α/β Kenyon cells (about nine in ten of the 857 Kenyon cells that contact MBON11 only there, judged by where their other outputs go). At exactly these synapses, dopamine-induced weakening recovered within about 10 minutes in isolated brains, while γ Kenyon-cell synapses showed no recovery while recorded (at least 17 minutes; over 30 minutes in the two recordings followed that long; Yamada, Davidson & Hige 2024). Restricted to its γ-lobe contacts, MBON11 reaches 638 Kenyon cells (36%), between MBON25 and MBON22 in the check above; that case has not been run, and matters less now that γ1pedc turns out to hold a short-term memory (result 10).

### 9. How much of the γ1pedc mark must be visible (Figure 19c; a short-term memory)

![Figure 19c: naming a real odor out of 32 against the visible shrink per memory, γ1pedc versus a random channel](figures/fig19c_y1pedc_visibility.png)

*Figure 19c.* Probability of naming the trained odor out of 32 (right axis: bits; 5 bits means always right) against how much one pairing visibly shrinks a synapse in EM. Orange: memory in γ1pedc (MBON11); blue: memory on a random output channel. Circles: a fly with no other memories; squares: 160 memories in all. Real odors, noisy synapse sizes, 96 flies per point.

Figure 19c repeats Figure 19b's real-odor Experiment 01 under Figure 20's graded visibility (noisy sizes), at η = 0.6 and 0.9 with half, three quarters or all of the weakening visible. The same 96 flies carry the trained memory either in MBON-γ1pedc>α/β (MBON11) or on a random channel, with identical background memories and microscope noise. Probability of naming the trained odor, γ1pedc / random channel:

| Visible shrink per memory (η, v) | No `W0`, 1 memory | No `W0`, 160 memories | Known `W0` (model), 1 memory | Known `W0` (model), 160 memories | Binomial, 160 memories |
| --- | --- | --- | --- | --- | --- |
| 90% (0.9, 1) | 1.00 / 0.90 | 1.00 / 0.80 | 1.00 / 0.98 | 1.00 / 0.94 | 1.00 / 0.68 |
| 82% (0.9, 0.75) | 1.00 / 0.77 | 1.00 / 0.67 | 1.00 / 0.94 | 1.00 / 0.89 | 1.00 / 0.66 |
| 68% (0.9, 0.5) | 0.58 / 0.23 | 0.92 / 0.45 | 1.00 / 0.90 | 1.00 / 0.83 | 0.99 / 0.62 |
| 60% (0.6, 1) | 0.12 / 0.07 | 0.72 / 0.27 | 1.00 / 0.88 | 1.00 / 0.78 | 0.99 / 0.55 |
| 50% (0.6, 0.75) | 0.04 / 0.05 | 0.21 / 0.14 | 1.00 / 0.80 | 1.00 / 0.64 | 0.94 / 0.42 |
| 37% (0.6, 0.5) | 0.04 / 0.04 | 0.04 / 0.04 | 0.93 / 0.55 | 0.95 / 0.40 | 0.80 / 0.29 |

γ1pedc beats a random channel in 30 of the 36 paired comparisons. The exceptions are the decoder without pre-learning weights at a shrink of 60% or less with one memory and 50% or less with 160, where both are low (at most 0.21), and the known-`W0` decoder at 90% with one memory, where both are near perfect. Without pre-learning weights the γ1pedc result has a sharp threshold that depends on the fly's other memories: with none, the odor is named in every fly at a visible shrink of 82% or more, in 58% at 68%, 12% at 60% and almost never below that; with 160 memories in all, in 92% at 68% and 72% at 60%. The threshold is set by the fitted visible step, not by the number of marked contacts (about 77 of the odor's 88 cells): without pre-learning weights the decoder fits a step of about 0.12 with one memory, and about 0.25 with 160 at shrinks of 68% or less (result 6), so a contact that visibly shrank by less than that no longer looks clearly learned. With pre-learning weights (the model decoder, or the binomial decoder, which also compares each weight with its starting value), γ1pedc is named in 80% to 95% of flies even at a 37% shrink. In the measured range of learning strength, a shrink of 80% or more corresponds to η = 0.9 with at least about 70% of the weakening visible. So for a γ1pedc memory the deciding measurement is how much one pairing visibly shrinks the synapses. Told the visible step, the decoder without starting sizes does better at middle shrinks on random channels, though far from perfectly (0.48 at a 60% shrink; result 7); that has not yet been run for γ1pedc.

More background memories do not make a memory easier to read in principle. They help the decoder without pre-learning sizes only because its fitted visible step is closer to the truth with 160 memories (result 6); a model of starting sizes shaped like real counts might remove the difference.

These numbers describe a short-term memory: γ1pedc's depression is gone within an hour of shock training (Huang et al. 2024), so they apply to a fly read soon after training, not to Experiment 01 (result 10). Fly counts with result 5's rule (`scripts/fly_power.py`):

| γ1pedc (Figure 19c) | P(correct) | Bits per fly | Flies for p < 0.001 at 80% power (range across the 95% interval) |
| --- | --- | --- | --- |
| No `W0`; 90% or 82% shrink; 1 or 160 memories | 1.00 | 5.0 | 2 |
| No `W0`; 68%; 1 memory | 0.58 | 2.0 | 7 (5 to 11) |
| No `W0`; 68%; 160 memories | 0.92 | 4.2 | 2 (2 to 4) |
| No `W0`; 60%; 1 memory | 0.12 | 0.1 | about 110 (37 to more than 200) |
| No `W0`; 60%; 160 memories | 0.72 | 2.7 | 5 (4 to 6) |
| Known `W0` (ideal bound); 37%; 1 memory | 0.93 | 4.3 | 2 (2 to 4) |

### 10. The 24-hour memory, in α3 (Figure 19e)

The figure for this result is at the [top of this page](#experiment-01-in-silico-the-short-answer).

Experiment 01 reads the fly 24 hours after training, and by then γ1pedc holds little of an aversive memory. After one optogenetic pairing its behavioural memory has largely decayed by 24 hours, and ten spaced pairings give a small one-day and no four-day memory; α3 shows no significant memory after one pairing, and one-day and four-day memory after ten spaced pairings (Aso & Rubin 2016, Figures 2C and 3B). In living flies trained with shock, the depression of MBON-γ1pedc>α/β's responses to the trained odor is gone within an hour and absent at 3 and 24 hours, while MBON-α3's builds over the training and lasts more than 24 hours (Huang et al. 2024, Figure 4 and Extended Data Figure 7).

Figure 19e reruns Figure 19c's 96 flies with the trained memory in MBON-α3 (MBON14) instead of MBON11, and in a second run in MBON-α2sc (MBON18), which contacts about as many Kenyon cells (46.9%) but showed no odor-specific change in Huang et al.'s recordings. Background memories, microscope noise, visibility draws and decoders are identical, so every fly is paired with its Figure 19c twin; three Figure 19c flies rerun through the new script with the memory in γ1pedc reproduced all 54 of their rows exactly. For α3 the visible shrink stands for the visible depression after a whole repeated-training session, modelled as one step. Probability of naming the trained odor, α3 / γ1pedc:

| Visible shrink (η, v) | No `W0`, 1 memory | No `W0`, 160 memories | Known `W0` (model), 1 memory | Known `W0` (model), 160 memories | Binomial, 160 memories |
| --- | --- | --- | --- | --- | --- |
| 90% (0.9, 1) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 1.00 |
| 82% (0.9, 0.75) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 1.00 |
| 68% (0.9, 0.5) | 0.45 / 0.58 | 0.85 / 0.92 | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.99 |
| 60% (0.6, 1) | 0.06 / 0.12 | 0.50 / 0.72 | 1.00 / 1.00 | 0.98 / 1.00 | 0.91 / 0.99 |
| 50% (0.6, 0.75) | 0.04 / 0.04 | 0.16 / 0.21 | 1.00 / 1.00 | 0.96 / 1.00 | 0.77 / 0.94 |
| 37% (0.6, 0.5) | 0.04 / 0.04 | 0.04 / 0.04 | 0.90 / 0.93 | 0.79 / 0.95 | 0.49 / 0.80 |

α3 reads almost as well as γ1pedc and is never better in any cell. With known pre-learning weights the model decoder names both in at least 96% of flies down to a 50% shrink; at 37% α3 falls behind, most with 160 memories (0.79 against 0.95; paired difference −0.16, 95% interval −0.24 to −0.08), and the binomial decoder with 160 memories falls behind from 50% (0.77 against 0.94). Without them the threshold is the same, about 80%, and α3 is a little worse at middle shrinks (paired differences −0.14 at 68% with one memory, 95% interval −0.26 to −0.01; −0.22 at 60% with 160, −0.36 to −0.08). The cause is the number of marked contacts: a real odor marks 32 to 69 of MBON14's contacts against 63 to 79 of MBON11's (medians 49.5 and 74.5). MBON14's starting sizes vary less than MBON11's (standard deviation of log synapse count 0.44 against 0.84), which should help the decoder without pre-learning sizes, but its fitted step is shared by all 36 channels: about 0.12 with one memory in every channel, and with 160 memories the same within 0.002 whether the trained memory sits in γ1pedc, α3 or α2sc. So the fly's other memories and its weak contacts set the step, not the compartment that learned. α2sc is within about 0.04 of α3 with known pre-learning weights; without them it is 0.06 to 0.10 lower at 68%, and at 60% with 160 memories, with every paired interval including zero.

Fly counts for α3, with result 5's rule: with known pre-learning weights, 2 flies at every shrink of 50% or more (at 37%, 2 with no other memories and 4 with 160). Without them, 2 flies at 82% or more; at 68%, 11 flies (7 to 15 across the 95% interval) with no other memories or 4 (2 to 5) with 160; at 60%, 10 (6 to 13) with 160 memories and more than 200 with none. Beyond Figure 19c's assumptions, this treats a spaced-training session as one depression step of the swept size, and the decoder still searches all 36 channels; how many memories α3 holds at once has not been tested. The prediction logged before this run was scored 6 of 6 ([decision log](docs/decision_log.md)).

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
2. **The scores are upper bounds.** The model-based decoder assumes the same learning rule that generated the data and is told what the table in [Model](#model) lists, including each candidate odor's exact KC code. Two mismatches have been tested. Real pre-learning weights are not lognormal: that costs little on noisy labels with the weakening fully visible (Figure 16), but with noisy sizes and only part of the weakening visible, the decoder without pre-learning weights reads the pile of single-synapse contacts as learning (results 6, 7 and 9; Figure 22). And all-or-none visibility: the decoder fails unless told `v` (Figure 17). Errors in the KC code are tested in Figure 18; mismatches in the learning rule and its compartments are not yet tested.
3. **Odor codes are modelled, not measured.** Figures 10 to 21 use random odors; Figures 19b, 19c and 19e use 32 real odors whose glomerular responses come from DoOR, passed through the model's KC encoding. In the model those codes overlap less than measured ones: 3-octanol and 4-methylcyclohexanol share 15% of active KCs, against about 30% in vivo (Hige et al. 2015). Blended distractors at 30% and 50% overlap cost little (Figure 18).
4. **Learning is simplified.** Each memory weakens one output channel (randomly chosen, except the trained memory in Figures 19b, 19c and 19e), by the same factor, permanently and without noise; in the fly, dopamine in a compartment acts on every output neuron there. One pairing weakens the KC-to-MBON-γ1pedc synapse by about 90% in a living fly (Hige et al. 2015) and about 55% in an isolated brain (Yamada, Davidson & Hige 2024), so the tested `η` values span the measured range. Real depression also differs between compartments and KC types, fades within about 10 minutes at some synapses (on MBON11, those from α/β Kenyon cells in the pedunculus; result 8), and coexists with a slower potentiation (Yamada et al. 2024). The γ1pedc results (Figures 19b and 19c) describe a short-term memory, and the best-documented 24-hour trace is in α3 (result 10); Figure 19e models α3's repeated training as one depression step of the swept size, which has not been measured.
5. **The measurement is borrowed, and there is one animal.** The EM noise parameters come from mouse cortical spines, not fly; fly KC-to-MBON synapses are polyadic presynaptic release sites, so the fly's size measure would be T-bar or active-zone size. The starting weight of each Kenyon cell–output neuron pair is its hemibrain synapse count, and the model shrinks it continuously, so it stands for a summed size per pair (for example total active-zone area); whether learning instead removes whole synapses, which matters most for the many pairs with 1 to 4 synapses, is untested. Whether the weakening is structurally visible is unknown. All results use one fly's wiring, whose "pre-learning" weights already carry that fly's own experience.
6. **One kind of trace is assumed.** Learning shrinks the summed size of each Kenyon cell–output neuron contact. The real trace could be an increase (in Kenyon cells, active-zone proteins rise for a few hours after aversive conditioning, Turrel et al. 2022; in the calyx, appetitive long-term memory increases the number of microglomeruli that respond to the trained odor, Baltruschat et al. 2021), a loss or gain of whole synapses, a new arrangement of synapses, or a change EM cannot see, such as in release probability. A change EM cannot see defeats a structural decoder only to the extent that no visible change comes with it, and the visible fraction `v` stands for that visible part. `v` covers any visible mark of the same sign that scales with the change: summed synapse size, T-bar or active-zone size, a protein label read by expansion microscopy, or synapse number at contacts with many synapses. It does not cover an increase, or the loss of whole synapses at contacts with 1 to 4 synapses.

## Relation to the challenge's fly experiment

The Memory Decoding Challenge's own first proposed experiment ([Experiment 01](https://aspirationalneuroscience.org/experiments/)) is this setting. A fly learns to associate one of about 32 odors with shock. The decoder predicts each odor's KC ensemble from the connectome and looks for KC-to-MBON depression concentrated in one odor's ensemble; naming the right odor would be worth about 5 bits. The experiment lists two preconditions: the trace must be readable in a single fly, and the KC-ensemble predictions must be accurate. This benchmark puts numbers on both.

| Experiment 01 | This benchmark | Status |
| --- | --- | --- |
| Trace readable in one fly, without its pre-learning weights | Figure 16 (pre-learning weights modelled within the animal); Figures 17, 20, 21, 19c and 19e (EM visibility and the visible step) | Partly: readable with a large visible shrink (about 80% with one memory); telling the decoder the visible step helps only partly and was tested on random channels only |
| Accurate KC-ensemble predictions | Figure 18 (wrong KCs in the predicted codes) | Partly: tolerance to random errors in the codes is quantified; whether codes predicted from a connectome match real KC responses is untested |
| One odor out of about 32 (about 5 bits) | Figures 19a to 21: each trained odor ranked against 31 untrained odors | Done, with random and real odors, at full and partial visibility |
| Real odors with known glomerular responses | Figures 19b, 19c and 19e: 32 odors from DoOR | Done, at full and partial visibility |
| Memory in shock-related compartments | Figures 19b, 19c and 19e: trained memory in a PPL1-targeted channel, in γ1pedc (MBON11) or in α3 (MBON14), at full and partial EM visibility; other memories on random channels | Partly: one channel per memory, not every output neuron of a compartment |
| Memory present at 24 hours | Figure 19e: memory in α3, where depression lasts more than 24 hours (Huang et al. 2024); the step after spaced training is swept, not measured | Partly |
| Trace in the output compartments, not in calyx inputs identifiable by glomerulus (Experiment 01 page, on Baltruschat et al. 2021) | Only KC-to-MBON weights carry the trace; PN-to-KC wiring is used to predict odor codes | Done |
| Randomized valence | Background memories on random channels; the trained memory in shock channels only | Partly: reward compartments not run |
| Blind decoding, with each fly's trained odor drawn at random | Assumed in the fly counts (`scripts/fly_power.py`) | Assumed |
| Each fly shown behaviourally to have learned | Every simulated fly learned | Not modelled |

## The experiment this points to

The missing number is the structural fraction of learning-induced depression at KC-to-MBON synapses. The structural changes reported so far are transient active-zone changes, not a lasting shrinkage: after paired aversive conditioning, the active-zone proteins Bruchpilot and Unc13A increase in Kenyon cells for a few hours, with lobe-specific dynamics (Turrel et al. 2022), and Bruchpilot clusters in Kenyon-cell active zones reorganize for a time after conditioning (Wu et al. 2025). For a 24-hour memory the place to look is α3 after spaced training, where depression of the output neuron's odor responses lasts more than 24 hours (Huang et al. 2024). Whether a lasting, odor-specific mark exists there, and in which direction, could be measured by comparing synapse number and size (for example T-bar or active-zone size) within calibration flies trained on a known odor: predict that odor's Kenyon cells from each fly's own wiring and compare their contacts with the rest (a proposed design, not one simulated here). Comparing all synapses of trained and untrained flies would dilute the signal: one odor marks only about 6% of MBON14's contacts (5% of MBON11's). Figures 17, 20, 21, 19c and 19e translate the measured fraction into expected readability. For α3: if each synapse's exact starting size were known (an ideal bound, since no real connectome provides it), a visible shrink of about 50% would be enough; without it, the decoder needs about 80%. Giving the decoder the measured step should help, but by how much in α3 has not been run. If the memory sits in α3, a decoder may need only the PN-to-KC wiring and MBON14's Kenyon-cell contacts, so proofreading could be limited to those; a decoder restricted to one output neuron has not been run. The same comparison at γ1pedc, soon after training, would also show whether MBON11's pedunculus contacts keep a mark (result 8).

## Related work

Reconstructing stored patterns from synaptic connectivity has been studied theoretically in recurrent attractor networks (Goldt et al. 2023). This project asks the same kind of question for a feedforward circuit where the storage site and learning rule are known, on real wiring, with an explicit EM measurement model. On the measurement side, Bartol et al. (2015) estimated that synapse size in rat hippocampus distinguishes about 26 strength levels, and Dorkenwald et al. (2022) found that cortical synapse sizes fall into two states plus noise. The label readout here is that binary reading: a weakened contact reads at 0.2 of its starting size (`1 − η` at `η = 0.8`), close to their small-to-large ratio of 0.224, which the early model used. Both readouts take their size noise (`σ = 0.52` in natural log) and miss rate (about 11%) from that paper. The size readout (Figures 17, 19c, 19e, 20 and 21) is the graded alternative, in which learning shrinks a contact continuously. The Brain Emulation Challenge (Carboncopies Foundation) uses the same known-answer approach at a larger scale, simulating whole pieces of tissue and their EM images to test circuit reconstruction; this project applies it to one narrow question, reading a single memory from synapse sizes.

## How this was built

- Python (NumPy, SciPy) with 205 tests (`pytest`; on a fresh clone 3 are skipped because they need local data files). When a figure reuses an earlier condition, its script checks that it reproduces the earlier numbers exactly (to 1e-9).
- [docs/decision_log.md](docs/decision_log.md) records every modelling choice, run and result with its date; corrections are added as new rows rather than by editing old ones.
- From Figure 12 on, a prediction with six checkable parts was written into the decision log before each run and scored afterwards: 3, 5, 4, 1, 2, 6, 6, 4, 6 and 3 of 6 parts right for Figures 12 to 21, then 2 for Figure 19b, 5 for Figure 19c, 5 for the reruns after the bug fix below, and 6 for Figure 19e. The Figure 16 prediction was logged after its sweep had started, the Figure 17 prediction after seeing one seed's fitted step sizes, two parts of the Figure 18 prediction after an independent review had reported numbers for the same cells, and four parts of the rerun prediction after checks on some of the same flies.
- Before release, an independent AI review of the code and claims found one bug (a shared random stream in Figure 13) and three overstated claims; all were fixed and logged.
- A second outside review (Gemini, Google, 2026-11-24) found a second bug: when fitting the model-based decoders by expectation–maximization, missed synapses were handled wrongly, which pulled the fitted visible step toward no change. Figures 16, 17, 18, 19a, 19c, 20 and 21 were rerun after the fix, and this page reports the corrected numbers. Fixing it exposed the weak-contact problem of result 6, which the bug had hidden, and the earlier short answer (about 60% visible shrink suffices without pre-learning weights) turned out to depend on it. The review also raised the pedunculus question (result 8) and several documentation points; its findings and their verification are summarized in the decision log.
- The project was built with AI assistance. Claude (Anthropic) helped design the experiments, wrote the logged predictions, and helped interpret the results and draft this README. Coding agents in the Cursor editor wrote most of the code from written specifications. I chose the direction, reviewed every plan and result, ran every experiment and kept the record.

## Data and attribution

Wiring comes from the hemibrain connectome v1.2.1 (FlyEM, Janelia Research Campus, with Google Research), accessed through neuPrint. The hemibrain data are licensed under CC-BY 4.0; data/hemibrain_kc_mbon.npz and the other wiring files in data/ are derived from it. If you use them, cite: Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443. https://doi.org/10.7554/eLife.57443

Olfactory receptor responses come from DoOR.data (https://github.com/ropensci/DoOR.data, commit db323a496577c4b4a72b5c2fcd1859e07521ffb5), licensed under CC BY-SA 4.0. data/door_panel_32.csv is derived from it (SFR-subtracted, clipped at 0, receptors averaged within a glomerulus). If you use it, cite: Münch, D. & Galizia, C. G. (2016). DoOR 2.0 — Comprehensive Mapping of Drosophila melanogaster Odorant Responses. Scientific Reports 6:21841. https://doi.org/10.1038/srep21841

The MIT licence in LICENSE covers the code; the data files keep the licences above.

Fetching the data yourself requires a neuPrint account; scripts read the token from the NEUPRINT_TOKEN environment variable and never store it.

## How to run

```bash
pip install -e .
pytest
```

`pip install -e ".[dev]"` if you want pytest installed via the project's optional deps. The wiring files are already in `data/`, so the two fetch scripts are only needed to download them again.

Figures 10 to 21 (current model). Run them in this order, because later summaries and identity checks read earlier results. Times are approximate, from one Windows desktop PC.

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
python scripts/fig17_visibility.py              # about 4 hours; checks itself against results/fig16_auc.csv
python scripts/fig17_summary.py
python scripts/make_figures_14_to_16.py         # also draws Figure 17
python scripts/fig18_robustness.py              # about 15 minutes; checks itself against results/fig16_auc.csv
python scripts/fig18_summary.py
python scripts/fig19_identification.py          # about 20 minutes; checks itself against Figure 18
python scripts/fig19_summary.py
python scripts/fig20_visibility_identification.py  # about 3.5 hours; checks itself against Figure 17
python scripts/fig20_summary.py
python scripts/fig21_told_step.py              # about 4 hours; checks itself against Figure 20
python scripts/fig21_summary.py
python scripts/fetch_door.py                   # downloads DoOR.data at a pinned commit; checks file hashes
python scripts/door_odors.py --write-panel     # rebuilds data/door_panel_32.csv
python scripts/fig19b_real_odors.py            # about 15 minutes
python scripts/fig19b_summary.py
python scripts/fig19c_y1pedc_visibility.py     # about 8 hours
python scripts/fig19c_summary.py
python scripts/check_weak_contact_tail.py      # about 10 minutes; the check in result 6
python scripts/fig22_weak_contacts.py          # seconds; Figure 22 from that check and the hemibrain counts
python scripts/fig19e_a3_visibility.py --check-identity  # a few minutes; reruns 3 Figure 19c flies in γ1pedc
python scripts/fig19e_a3_visibility.py                   # α3; about 4 hours
python scripts/fig19e_a3_visibility.py --routing a2sc    # α2sc; can run beside the α3 run
python scripts/fig19e_summary.py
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

- With 20 or more memories per fly, Figures 19a, 20 and 21 rank every memory of a fly as a separate trial, and those trials share the fly and its odor panel, so their error bars at those loads are too narrow (20 flies per load). The means are unaffected, and Figures 19b, 19c and 19e use one trial per fly.
- The default log-likelihood floor (log 10⁻¹²) is itself a choice: moving it to log 10⁻⁶ changes the exact-size AUCs at 640 memories by about 0.01 to 0.02 (one seed; `results/fig15_clamp.csv`).
- k-WTA breaks ties by preferring higher KC index; harmless with continuous random odors, but binary odors or integer inputs would bias which KCs are active. Six of the 32 real odors (Figures 19b, 19c and 19e) have an exact tie at the 88th KC, so their codes depend on this rule.
- Depression compounds multiplicatively on repeated hits, so weight depth carries information about shared KCs that may help or hurt decoding.
- Degree normalization is an idealized stand-in for how real KCs might compensate for their number of inputs.
- The real PN-to-KC wiring decodes slightly worse than degree-matched random wiring (about 1 to 2 AUC points); the cause is not yet known ([docs/early_results.md](docs/early_results.md)).
- The Figure 16 prediction was logged after its sweep had started (see [docs/decision_log.md](docs/decision_log.md)).
- Limitations specific to Figures 1 to 9 are listed in [docs/early_results.md](docs/early_results.md).

## Roadmap

- [x] Blind decoder with no candidate list (early toy model; degrades quickly as memories accumulate)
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
- [x] The 24-hour compartment, α3, at partial EM visibility, with α2sc alongside (Figure 19e)
- [x] Why the decoder without pre-learning sizes needs about an 80% visible shrink: the pile of single-synapse contacts (Figure 22)
- [ ] The visible step told, in α3 (the γ-lobe-only γ1pedc run, once planned as Figure 19d, was dropped: γ1pedc holds a short-term memory)
- [ ] A decoder restricted to the trained output neuron (MBON14 for α3), and α3's capacity for several memories
- [ ] A model of starting sizes shaped like real synapse counts, so the decoder without pre-learning weights can fit the visible step
- [ ] Figure 17 at the strong end of the measured η (about 0.9)
- [ ] Route memories to real compartments (dopamine-neuron-to-compartment map); Figures 19b, 19c and 19e route the trained memory only, one channel per memory
- [ ] Model-mismatch tests: compartment-specific η and lifetime, recovery, potentiation, noisy learning
- [ ] A trace that grows, or changes synapse number, instead of shrinking
- [ ] The single-synapse pile in another connectome (FlyWire), to check it is not a reconstruction artefact
- [ ] Species-average priors from several fly connectomes (KCs cannot be matched one-to-one across flies)
- [ ] Preprint

## References

- Aso, Y., Hattori, D., Yu, Y., et al. (2014). The neuronal architecture of the mushroom body provides a logic for associative learning. eLife 3:e04577.
- Aso, Y., & Rubin, G. M. (2016). Dopaminergic neurons write and update memories with cell-type-specific rules. eLife 5:e16135.
- Aspirational Neuroscience. Experiments that would win: Experiment 01, Drosophila mushroom body. https://aspirationalneuroscience.org/experiments/ (accessed 2026-11-27).
- Baltruschat, L., Prisco, L., Ranft, P., Lauritzen, J. S., Fiala, A., Bock, D. D., & Tavosanis, G. (2021). Circuit reorganization in the Drosophila mushroom body calyx accompanies memory consolidation. Cell Reports 34:108871.
- Bartol, T. M., Bromer, C., Kinney, J., et al. (2015). Nanoconnectomic upper bound on the variability of synaptic plasticity. eLife 4:e10778.
- Carboncopies Foundation. The Brain Emulation Challenge. https://carboncopies.org/Research/BrainGenix/Challenge/Overview/ (accessed 2026-11-25).
- Dorkenwald, S., et al. (2022). Binary and analog variation of synapses between cortical pyramidal neurons. eLife 11:e76120.
- Goldt, S., Krzakala, F., Zdeborová, L., & Brunel, N. (2023). Bayesian reconstruction of memories stored in neural networks from their connectivity. PLoS Computational Biology 19(1):e1010813.
- Hige, T., Aso, Y., Modi, M. N., Rubin, G. M., & Turner, G. C. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in Drosophila. Neuron 88:985–998.
- Huang, C., Luo, J., Woo, S. J., Roitman, L. A., Li, J., Pieribone, V. A., Kannan, M., Vasan, G., & Schnitzer, M. J. (2024). Dopamine-mediated interactions between short- and long-term memory dynamics. Nature 634:1141–1149.
- Li, F., Lindsey, J. W., Marin, E. C., et al. (2020). The connectome of the adult Drosophila mushroom body provides insights into function. eLife 9:e62576.
- Münch, D. & Galizia, C. G. (2016). DoOR 2.0 — Comprehensive Mapping of Drosophila melanogaster Odorant Responses. Scientific Reports 6:21841.
- Scheffer, L. K., Xu, C. S., Januszewski, M., et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443.
- Turrel, O., Ramesh, N., Escher, M. J. F., Pooryasin, A., & Sigrist, S. J. (2022). Transient active zone remodeling in the Drosophila mushroom body supports memory. Current Biology 32(22):4900–4913.e4.
- Wu, H., Maekawa, Y., Eno, S., Kondo, S., & Yamagata, N. (2025). Profiling presynaptic scaffolds using split-GFP reconstitution reveals cell-type-specific spatial configurations in the fly brain. eLife, reviewed preprint 107663.
- Yamada, D., Davidson, A. M., & Hige, T. (2024). Cyclic nucleotide-induced bidirectional long-term synaptic plasticity in Drosophila mushroom body. Journal of Physiology 602:2019–2045.
