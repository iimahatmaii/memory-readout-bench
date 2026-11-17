# Decision log

Modeling choices, rationale, and references. Append an entry after each implementation step.

| Date | Choice | Why | Reference |
|------|--------|-----|-----------|
| 2026-11-17 | `J` is binary with exactly `c=6` PN inputs per KC (no weight variation) | Spec asks for binary random claws; degree ~6–7 matches optimal KC input degree | Litwin-Kumar et al. 2017, *Neuron*; Dasgupta et al. 2017, *Science* |
| 2026-11-17 | Odors = i.i.d. Uniform[0, 1) over PNs | Spec only requires a nonnegative random PN vector; uniform is simplest dense nonnegative draw with no extra sparsity assumption at the PN layer | PROJECT_SPEC “An odor = a nonnegative random vector over PNs” |
| 2026-11-17 | k-WTA keeps exactly `round(f · N_KC)` winners; ties broken by preferring higher KC index | Guarantees exact coding level (test 2); deterministic under a fixed `J`/odor without injecting extra RNG into encoding | APL-like global inhibition stand-in (PROJECT_SPEC) |
| 2026-11-17 | Explicit `np.random.Generator` required; no module-level RNG | Reproducibility and seed tests; matches project rule against global randomness | `.cursor/rules/project.mdc` |
| 2026-11-17 | `W` shape `(2, N_KC)`, rows approach=0 / avoid=1, init all 1s | Matches MBON competition readout; learning is depression from strong naive weights | Aso et al. 2014, *eLife*; Hige et al. 2015, *Neuron* |
| 2026-11-17 | Three-factor rule: punish → multiply approach weights at active KCs by `(1-η)`; reward → avoid row | Pre × dopamine eligibility; η=0.8 default as in spec | Hige et al. 2015, *Neuron*; PROJECT_SPEC |
| 2026-11-17 | “Depressed” synapse = `W < 1` for analytic occupancy test | Any hit multiplies by `(1-η)<1`, so ever-depressed ≡ below naive 1; matches `1-(1-f)^K_c` | PROJECT_SPEC test 3 |
| 2026-11-17 | Distractor “≈ 0” checked as `|v_dist| < 0.2 · v_conditioned` after one punish | Sparse KC overlap leaves small residual valence vs full conditioned population | PROJECT_SPEC test 5 |
| 2026-11-17 | Known limitation: k-WTA breaks ties by KC index | Harmless with continuous random odors. Binary odors or integer synapse counts from real wiring create many ties and would bias which KCs are active toward high indices | Replace with random tie-breaking before using real wiring (week 7) |
| 2026-11-17 | Odors are independent Uniform[0,1) vectors | Simplest starting point, but real odors overlap, so decoding is easier here than in reality | Add an odor-correlation parameter in weeks 2–3 |
| 2026-11-17 | Depression compounds multiplicatively on repeated hits | A synapse used by two memories sits at (1−η)² = 0.04, so depth of depression carries information about how many memories share a KC. This may help or hurt decoding | Check in the week 2 decoder results |
| 2026-11-17 | Conditioned score = max over compartments of total drop in MBON drive vs naive weights | A conditioned odor's active KCs are all depressed in one compartment; taking the max catches either valence. Simple baseline for the harder decoders | PROJECT_SPEC decoding task 1 |
| 2026-11-17 | Candidate decoder is perfect up to about 40 memories and falls to AUC 0.79 at 320 | Depressed synapses accumulate until distractors overlap depressed KCs. This falloff is the main curve for Figure 1. Limitation: it assumes the candidate odors are known and uncorrelated | Own sweep, 10 seeds, 100 distractors |
| 2026-11-17 | Figure 1 shows the upper bound: exact weights, known candidates, uncorrelated odors | Decoding stays near perfect to about 80 memories, then falls (AUC 0.97 at 160, 0.79 at 320, 0.66 at 640). It works past binary saturation only because weight depth is read exactly, which real EM cannot do | scripts/fig1_decoding_vs_memories.py, 20 seeds |