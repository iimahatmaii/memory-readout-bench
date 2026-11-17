# Decision log

Modeling choices, rationale, and references. Append an entry after each implementation step.

| Date | Choice | Why | Reference |
|------|--------|-----|-----------|
| 2026-11-17 | `J` is binary with exactly `c=6` PN inputs per KC (no weight variation) | Spec asks for binary random claws; degree ~6–7 matches optimal KC input degree | Litwin-Kumar et al. 2017, *Neuron*; Dasgupta et al. 2017, *Science* |
| 2026-11-17 | Odors = i.i.d. Uniform[0, 1) over PNs | Spec only requires a nonnegative random PN vector; uniform is simplest dense nonnegative draw with no extra sparsity assumption at the PN layer | PROJECT_SPEC “An odor = a nonnegative random vector over PNs” |
| 2026-11-17 | k-WTA keeps exactly `round(f · N_KC)` winners; ties broken by preferring higher KC index | Guarantees exact coding level (test 2); deterministic under a fixed `J`/odor without injecting extra RNG into encoding | APL-like global inhibition stand-in (PROJECT_SPEC) |
| 2026-11-17 | Explicit `np.random.Generator` required; no module-level RNG | Reproducibility and seed tests; matches project rule against global randomness | `.cursor/rules/project.mdc` |
