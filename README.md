# Elastic Strided Looping: Router-Free Anytime Inference and the Elasticity Tax in Recurrent-Depth Transformers

[![Paper #2 DOI](https://img.shields.io/badge/Zenodo-Paper%20%232%20DOI%2010.5281%2Fzenodo.24650042-blue)](https://doi.org/10.5281/zenodo.24650042)
[![Paper #1 DOI](https://img.shields.io/badge/Zenodo-Paper%20%231%20DOI%2010.5281%2Fzenodo.24637768-informational)](https://doi.org/10.5281/zenodo.24637768)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Official code and experimental scripts for **"Elastic Strided Looping: Router-Free Anytime Inference and the Elasticity Tax in Recurrent-Depth Transformers"** by **Faheem Sarwar** — a companion study to [Deterministic Strided Looping (DOI: 10.5281/zenodo.24637768)](https://doi.org/10.5281/zenodo.24637768).

---

## Overview

Static looped Transformers are brittle at deployment: a model trained at one fixed depth collapses when forced to run at a shallower or deeper compute budget.

**Elastic Strided Looping** trains a single weight-tied checkpoint by cycling across discrete strided compute budgets (`6 ops`, `11 ops` Coarse-to-Fine, and `18 ops`) using schedule-specific scalar pass gates (zero learned routers, zero meaningful parameter overhead). At inference time, the same checkpoint can dial its latency and depth on demand.

---

## Key Results

### 1. TinyStories Language Modeling: Cross-Budget Matrix & SLN Ablation (Val PPL ↓, A100)

| Train Mode | Eval @ 6 ops | Eval @ 11 ops (C2F) | Eval @ 18 ops | Train (s) |
| :--- | :---: | :---: | :---: | :---: |
| `static_1pass` | **9.26** | 13.82 | 20.35 | **351.7** |
| `static_c2f` (Paper #1) | 17.55 | **9.14** | 50.27 | 404.7 |
| `static_3pass` | 12.66 | 13.57 | **9.43** | 469.7 |
| `elastic_strided` (3-Budget) | 10.18 | 10.18 | **10.12** | 410.5 |
| `elastic_3b_sln` (3-Budget + SLN) | 10.54 | 10.53 | 10.47 | 407.7 |
| **`elastic_2b_sln` (2-Budget `{6, 11}`)** | **9.80** | **9.73** | 22.42* | **379.8** |

*\*`18_ops` was excluded from `elastic_2b_sln` training.*

### 2. Multi-Hop Pointer Chasing: Cross-Budget Matrix (3-Seed Mean ± Std, $N=16$)

| Train Mode | H=8 @ 6 ops | H=8 @ 11 ops | H=8 @ 18 ops | H=10 @ 6 ops | H=10 @ 11 ops | H=10 @ 18 ops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `static_1pass` | **48.1 ± 29.1%** | 24.8 ± 9.5% | 31.1 ± 9.5% | 36.3 ± 31.0% | 20.1 ± 10.5% | 17.7 ± 11.6% |
| `static_c2f` | 21.6 ± 7.0% | **61.1 ± 34.8%** | 17.8 ± 3.2% | 18.0 ± 4.3% | **47.8 ± 31.2%** | 16.7 ± 3.7% |
| `static_3pass` | 16.0 ± 2.2% | 16.1 ± 3.4% | 23.0 ± 2.3% | 13.7 ± 2.3% | 13.2 ± 2.0% | 10.2 ± 2.0% |
| **`elastic_strided`** | **42.5 ± 38.3%** | **44.0 ± 37.9%** | **44.5 ± 37.6%** | **38.7 ± 36.9%** | **38.6 ± 36.1%** | **37.6 ± 35.3%** |

### Key Takeaways
* **Static Brittleness:** Every static model collapses off-diagonal (`static_c2f` degrades from `9.14` to `17.55` PPL at 6 ops and `50.27` PPL at 18 ops).
* **Zero Collapse + Self-Distillation:** One `elastic_strided` checkpoint stays flat across all three budgets (`10.18 → 10.18 → 10.12` PPL) and on pointer chasing `seed=123` reaches **96.6% @ 6 ops** (beating dedicated `static_1pass` at `87.3%`).
* **Solving the Elasticity Tax:** Switchable Final LayerNorm (`elastic_3b_sln`) *worsens* 3-budget PPL (`10.54` vs. `10.18`) due to update dilution. Pruning the stagnating 18-op pass (`elastic_2b_sln`, `{6, 11}` ops) cuts the elasticity tax in half (`9.80 → 9.73` PPL), restores monotonic scaling, and trains **6.2% faster** than `static_c2f`.

---

## Repository Structure

```text
.
├── experiments/
│   ├── elastic_pointer_chasing.py      # 3-seed 4x3 cross-budget pointer chasing
│   ├── elastic_tinystories_lm.py       # 4x3 cross-budget TinyStories LM (A100)
│   └── elastic_sln_ablation.py         # Switchable LayerNorm & 2-budget pruning ablation
├── paper/
│   └── main.tex                        # IEEEtran LaTeX manuscript source
└── README.md
