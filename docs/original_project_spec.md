> This is the original week-1 plan (November 2026). The model has since changed substantially; see README.md for the current design.

# memory-readout-bench — Project Spec & Week 1 Plan

**Working title:** *When can a memory be read from wiring? A decodability benchmark on the fly mushroom body*

**Core question:** Given only a static connectome (wiring + synapse sizes), when can we recover what an animal learned — and how does that depend on the plasticity rule, the number of stored memories, and the quality of the EM measurement?

**Why the mushroom body:** associative memories (odor → valence) are stored as dopamine-gated depression of Kenyon cell (KC) → mushroom body output neuron (MBON) synapses. The circuit is small, well characterized, and fully mapped in public EM data (hemibrain, FlyWire). Ground truth is exact because we simulate the learning ourselves.

---

## Roadmap (12 weeks)

| Weeks | Goal | Deliverable |
|---|---|---|
| 1 | Minimal model + tests | Working, tested simulator |
| 2 | First decoders | Figure 1: decoding accuracy vs number of memories |
| 3 | Clean-up + write-up | Public repo + 2-page summary → send for feedback |
| 4–6 | EM measurement model (dropout, size noise, missing dopamine info) | Decodability maps |
| 7–9 | Real wiring (hemibrain/FlyWire PN→KC→MBON) | Synthetic vs real comparison |
| 10–12 | Preprint + outreach | bioRxiv/arXiv preprint, talk at Aspirational Neuroscience |

---

## Week 1: the model

### Circuit
- **PNs (projection neurons):** `N_PN = 50` (≈ one per glomerulus). An odor = a nonnegative random vector over PNs.
- **KCs (Kenyon cells):** `N_KC = 2000`. Each KC receives `c = 6` randomly chosen PN inputs (binary weights). Matrix `J` (N_KC × N_PN).
- **Sparse coding:** KC activity = top-`f` fraction (k-winners-take-all, `f = 0.05`), standing in for APL feedback inhibition. KC representation `k(odor)` is binary.
- **MBONs:** 2 output neurons: `approach` and `avoid`. KC→MBON weights `W` (2 × N_KC), all initialized to 1.
- **Behavior readout:** `valence(odor) = W[avoid]·k − W[approach]·k` (positive → avoid).

### Learning rule (three-factor)
When odor `o` is paired with dopamine signalling punishment:
`W[approach, i] ← W[approach, i] · (1 − η)` for every KC `i` active in `k(o)`.
(Reward depresses the `avoid` compartment instead.) Pre-synaptic activity × dopamine → depression. `η = 0.8` to start.

### Memories
Train `K` random odors, each with a random valence (punish/reward). Keep `M` additional unconditioned "distractor" odors as negatives.

### Decoding tasks (week 2, but design data structures for them now)
1. **Candidate-odor decoder (easier):** given connectome (`J`, `W`) and a list of candidate odors, decide which were conditioned and with what valence. Score = drop in MBON drive vs naive weights. Metric: ROC-AUC, valence accuracy.
2. **Blind decoder (harder, more interesting):** no candidates. Find the set of depressed KC→MBON synapses, then back-project through `J` to reconstruct the odor's PN pattern. Metric: cosine similarity between reconstructed and true odor.

---

## Tests to write FIRST (before trusting any result)

1. **Shapes & seeds:** all matrices have correct shapes; same seed → identical results.
2. **Coding level:** every odor activates exactly `round(f · N_KC)` KCs.
3. **Analytic check:** after `K` random memories, fraction of depressed synapses in a compartment ≈ `1 − (1 − f)^(K_c)` where `K_c` is memories routed to that compartment. Tolerance a few %.
4. **Sanity extremes:** `K = 1`, no noise → candidate decoder AUC = 1.0. `K = 0` (no learning) → AUC ≈ 0.5.
5. **Behavior check:** a conditioned punished odor produces positive (avoid) valence; a distractor gives ≈ 0.

If any test fails, nothing downstream counts.

---

## Repo structure

```
memory-readout-bench/
├── README.md
├── pyproject.toml
├── .cursor/rules/project.mdc
├── src/mrb/
│   ├── __init__.py
│   ├── circuit.py      # build J, odors, KC coding (k-WTA)
│   ├── learning.py     # three-factor depression rule
│   ├── decoders.py     # candidate + blind decoders (week 2)
│   └── metrics.py      # AUC, cosine similarity
├── tests/
│   ├── test_circuit.py
│   └── test_learning.py
├── notebooks/
│   └── 01_first_figure.ipynb
└── docs/
    └── decision_log.md # every modeling choice + why + reference
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pytest`. No PyTorch until the GNN stage.

---

## Cursor rules file (`.cursor/rules/project.mdc`)

```
This is a computational neuroscience research project for a PhD portfolio.
- Keep code simple, explicit, and NumPy-based. No unnecessary abstractions.
- Every function gets a docstring stating the biological meaning of its inputs/outputs.
- Write or update a pytest test for every new function.
- Never change a test to make it pass without explaining why the test was wrong.
- Use a seeded np.random.Generator passed explicitly; no global randomness.
- After writing code, explain it in plain language so the author can defend it.
```

---

## Cursor prompts (use in order, review each before moving on)

1. *"Read PROJECT_SPEC.md. Create the repo structure and pyproject.toml. Don't implement anything yet."*
2. *"Implement circuit.py: random PN→KC matrix J with c inputs per KC, random odor generation, and k-WTA KC coding. Then write tests 1–2 from the spec."*
3. *"Implement learning.py with the three-factor depression rule. Write tests 3 and 5, including the analytic depressed-fraction check."*
4. *"Write a minimal candidate-odor decoder and test 4 (K=1 → AUC 1.0, K=0 → AUC ≈ 0.5)."*

After each step: run `pytest`, read every line, and add an entry to `docs/decision_log.md`.

---

## Key references (read the relevant parts, cite in decision log)
- Aso et al. 2014, *eLife* — mushroom body anatomy and compartments
- Hige et al. 2015, *Neuron* — dopamine-induced depression at KC→MBON synapses
- Litwin-Kumar et al. 2017, *Neuron* — optimal KC input degree (~6–7 PNs)
- Dasgupta, Stevens & Navlakha 2017, *Science* — fly olfactory circuit as sparse random projection
- Li et al. 2020, *eLife* — hemibrain mushroom body connectome (for weeks 7–9)
