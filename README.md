# memory-readout-bench

Can a memory be read from a static wiring diagram? This repository builds an open, fully controlled benchmark for that question using a simplified fly mushroom body. I simulate dopamine-gated learning, degrade the resulting synaptic weights the way electron microscopy would, and measure how many memories a decoder can still recover. The goal is a map of which memory loads and measurement qualities make memory decoding possible in principle.

## Question

Given only a static connectome (wiring + synapse sizes), when can we recover what an animal learned — and how does that depend on the plasticity rule, the number of stored memories, and the quality of the EM measurement?

## Approach

**Circuit.** Projection neurons (`N_PN = 50`) send a binary random projection `J` to Kenyon cells (`N_KC = 2000`), with exactly `c = 6` PN inputs per KC. An odor is a nonnegative random vector over PNs; KC activity is top-`f` k-winners-take-all (`f = 0.05`), a stand-in for APL feedback. Two MBONs (approach, avoid) read out KC activity via weights `W` initialized to 1; valence is `W[avoid]·k − W[approach]·k`.

**Learning rule.** Dopamine-gated three-factor depression: when an odor is paired with punishment, active KC→approach weights are multiplied by `(1 − η)` (`η = 0.8`); reward depresses the avoid compartment instead. `K` random odors are trained with random valence; additional unconditioned distractors serve as negatives.

**Decoder.** The candidate-odor decoder is given `J`, trained `W`, and a list of candidate odors. It re-encodes each odor, scores the max drop in MBON drive versus naive weights of 1 across compartments, and predicts valence from which compartment dropped more. Metrics are conditioned ROC-AUC and valence accuracy.

**Measurement model.** Observable EM weights are produced by `degrade`: multiplicative log-normal size-to-weight noise (`sigma`), a lower floor on observable weight, and random synapse dropout (missed synapses replaced by naive 1.0). Conditions are applied one at a time to the true `W`.

## Results

![Figure 1: candidate-odor decoding vs number of stored memories](figures/fig1_decoding_vs_memories.png)

*Figure 1.* Mean conditioned AUC over 20 seeds stays near 1.0 through `K = 80` (0.996), then falls to 0.972 at `K = 160`, 0.792 at `K = 320`, and 0.658 at `K = 640`. This is an upper bound: exact weights, known candidate odors, and uncorrelated Uniform[0, 1) odors, with 100 distractors per run.

![Figure 2: candidate-odor decoding under EM measurement degradation](figures/fig2_measurement_degradation.png)

*Figure 2.* Lognormal noise alone barely changes performance (`sigma = 0.5` and `sigma = 1.0` stay close to perfect at every `K`). A floor of 0.2 collapses AUC to ~0.50 by `K = 320`, and 50% dropout collapses earlier (mean AUC 0.803 at `K = 80`, 0.565 at `K = 160`). These curves are for the current sum-of-drops decoder, which averages noise across 100 KCs; dropout is treated as unknown to the decoder, so the dropout curve is a pessimistic case.

## How to run

```bash
pip install -e .
pytest
python scripts/fig1_decoding_vs_memories.py
python scripts/fig2_measurement_degradation.py
```

`pip install -e ".[dev]"` if you want pytest installed via the project's optional deps. The figure scripts write `results/fig1.csv` / `results/fig2.csv` and the PNGs under `figures/`.

## Known limitations

- k-WTA breaks ties by preferring higher KC index; harmless with continuous random odors, but binary odors or integer synapse counts from real wiring would bias which KCs are active.
- Odors are independent Uniform[0, 1) vectors; real odors overlap, so decoding is easier here than in reality.
- Depression compounds multiplicatively on repeated hits, so weight depth carries shared-KC information that may help or hurt decoding.
- The candidate decoder assumes known, uncorrelated candidate odors.
- Figure 1 reads exact weight depth, which real EM cannot do.
- EM measurement parameters are placeholders, and dropout is treated as unknown to the decoder.

## Roadmap

- Blind decoder (no candidate list; recover odors from depressed synapses via `J`)
- Correlated odors
- Real FlyWire / hemibrain mushroom body wiring
- Preprint
