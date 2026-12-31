# EUSQ: Epistemic Uncertainty-Driven Search and Q-Guided DPO for Adaptive RAG Query Rewriting

Official code and data for the paper

> **EUSQ: Epistemic Uncertainty-Driven Search and Q-Guided DPO for Adaptive RAG Query Rewriting** — Pu Li, Yunlong Wang, Yafeng Chen, Min Huang, Yuncheng Jiang, Yong Tang. *Applied Sciences*.

This repository provides the source code, the pre-processed datasets, the raw experimental outputs, and the reproduction scripts for all results reported in the paper (Tables 2–4 and Figures 2–5).

---

## Overview

EUSQ formulates multi-step query rewriting as a **Markov Decision Process (MDP)** and trains a rewriter to adaptively decide whether to continue rewriting or stop, instead of using a fixed number of steps. It has two core components:

- **EUD-MCTS** (Epistemic-Uncertainty-Driven Monte Carlo Tree Search): explores the rewriting space with an entropy-adaptive branching factor, collecting Q-valued trajectories that serve as step-level process supervision.
- **Q-DPO** (Q-value-guided Direct Preference Optimization): distills the step-level action preferences obtained from EUD-MCTS into the rewriting model, using the Q-value difference as the training weight.

After training, the rewriter autonomously performs rewriting / termination decisions at inference time without any external search or reward model.

---

## Citation

```bibtex
@article{li2026eusq,
  title     = {EUSQ: Epistemic Uncertainty-Driven Search and Q-Guided DPO for Adaptive RAG Query Rewriting},
  author    = {Pu Li and Yunlong Wang and Yafeng Chen and Min Huang and Yuncheng Jiang and Yong Tang},
  journal   = {Applied Sciences},
  year      = {2026},
  publisher = {MDPI}
}
```

---

## Repository Structure

```
EUSQ/
├── README.md
├── LICENSE
├── requirements.txt
├── configs/                     # hyperparameter configs
│   ├── eusq_qwen3_8b.yaml
│   └── eusq_llama3_8b.yaml
├── data/
│   ├── datasets/                # pre-processed train/test splits
│   │   ├── hotpotqa/{train,dev}.jsonl
│   │   ├── strategyqa/train.jsonl
│   │   ├── ambig_qa/{train,dev}.jsonl
│   │   └── popqa/test.jsonl
│   ├── retrieval_corpus/        # wiki18_100w.jsonl (download link in §Data)
│   └── index/                   # E5 flat index (build via scripts/build_index.sh)
├── src/
│   ├── eud_mcts.py              # EUD-MCTS search + process-supervision collection
│   ├── q_dpo.py                 # Q-DPO preference optimization
│   ├── sft.py                   # supervised fine-tuning stage
│   ├── retriever.py             # E5 dense retriever wrapper
│   ├── generator.py             # answer generator (Qwen3-Max)
│   ├── evaluate.py              # EM / F1 metric implementation
│   └── utils.py
├── scripts/
│   ├── build_index.sh
│   ├── run_baselines.sh
│   ├── run_eud_mcts.sh
│   ├── train_eusq.sh
│   └── evaluate.sh
├── predictions/                 # per-sample predictions of ALL methods (raw data)
│   ├── hotpotqa/{method}.jsonl
│   ├── strategyqa/{method}.jsonl
│   ├── ambig_qa/{method}.jsonl
│   └── popqa/{method}.jsonl
├── trajectories/                # EUD-MCTS search trajectories (process supervision)
├── figures/                     # raw data + plotting scripts for Figures 2–5
│   ├── fig2_ab_test.csv
│   ├── fig3_branch_distribution.csv
│   ├── fig4_depth_distribution.csv
│   ├── fig5_case_study.jsonl
│   └── plot_fig*.py
└── results/
    ├── table2_main_results.csv
    ├── table3_efficiency.csv
    └── table4_ablation.csv
```

---

## Environment

- Python 3.10+
- PyTorch 2.x (CUDA recommended)
- `transformers`, `sentence-transformers` (E5 retriever), `faiss-cpu`/`faiss-gpu`
- Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Data

### 1. Benchmark datasets (public)

| Dataset   | Task        | Official source |
|-----------|-------------|-----------------|
| HotpotQA  | Multi-hop QA  | https://hotpotqa.github.io |
| StrategyQA| Multi-hop QA  | https://allenai.org/data/strategyqa |
| AmbigQA   | Ambiguous QA  | https://nlp.cs.washington.edu/ambigqa |
| PopQA     | Single-hop QA | https://github.com/AlexTMallen/adaptive-retrieval |

The pre-processed FlashRAG-format splits are available at
https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets.
The exact train/test subsets used in the paper (HotpotQA 1000/500, StrategyQA 800/400,
AmbigQA 600/300, PopQA 400/200) are produced by `scripts/prepare_splits.py` with a
fixed random seed (42), and the resulting files are provided under `data/datasets/`.

### 2. Retrieval corpus

The Wikipedia 2018 corpus `wiki18_100w.jsonl` (21,015,324 passages, one
`{"id", "contents"}` per line) is used for dense retrieval:

- Hugging Face: https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets (`retrieval-corpus`)
- ModelScope: https://www.modelscope.cn/datasets/hhjinjiajie/FlashRAG_Dataset (`retrieval_corpus`)

Place the file at `data/retrieval_corpus/wiki18_100w.jsonl`, then build the E5 index:

```bash
bash scripts/build_index.sh
```

---

## Reproduction

### Step 1 — Prepare data

```bash
python scripts/prepare_splits.py --seed 42   # writes data/datasets/*
```

### Step 2 — Build the retrieval index

```bash
bash scripts/build_index.sh                    # E5-base-v2, flat index
```

### Step 3 — Run baselines

All baselines in Table 2 (`No Retrieval`, `Standard`, `LLM Rewrite`, `HyDE`,
`Query2Doc`, `SFT`, `RaFe`, `RRR`, `Q-PRM`):

```bash
bash scripts/run_baselines.sh
```

Per-sample predictions are written to `predictions/<dataset>/<method>.jsonl`.

### Step 4 — Run EUD-MCTS (collect process supervision)

```bash
bash scripts/run_eud_mcts.sh
```

This performs entropy-adaptive tree search with a frozen Qwen3-Max policy prior and
writes the search trajectories (state, action, Q-value) to `trajectories/`.

### Step 5 — Train EUSQ (SFT → Q-DPO)

```bash
bash scripts/train_eusq.sh --backbone qwen3-8b   # or llama3-8b
```

Two stages: supervised fine-tuning on high-value trajectories, then Q-value-guided DPO.

### Step 6 — Evaluate

```bash
bash scripts/evaluate.sh
```

Computes EM and F1 (SQuAD-style normalization, max over golden answers) and reproduces
Table 2. Table 3 (efficiency) and Table 4 (ablation) use the same scripts with the
corresponding configurations in `configs/`.

---

## Key Hyperparameters

| Component | Parameter | Value |
|-----------|-----------|-------|
| MDP       | discount γ | 0.99 |
| EUD-MCTS  | PUCT coefficient c_puct | 1.5 |
| EUD-MCTS  | base branching K_base / min / max | 3 / 1 / 5 |
| EUD-MCTS  | entropy scale α | 2.0 |
| EUD-MCTS  | rollouts per state-action n | 5 |
| Q-DPO     | visit-count threshold N_min | 5 |
| Q-DPO     | Q-difference threshold δ | 0.05 |
| Q-DPO     | DPO temperature β | 0.1 |
| Retriever | E5 | intfloat/e5-base-v2 |
| Generator | Qwen3-Max | — |
| Rewriter  | Qwen3-8B-Instruct / Llama-3-8B-Instruct | — |
| Random seed | — | 42 |

---

## Results

The final numbers in the paper can be regenerated from the files in `results/`:

- `results/table2_main_results.csv` — EM / F1 of all methods on the four datasets.
- `results/table3_efficiency.csv` — search time, token consumption and speedup on HotpotQA.
- `results/table4_ablation.csv` — ablation (w/o EUD-MCTS, w/o Q-DPO, w/o SFT).

Raw data behind Figures 2–5 (online A/B test, branch distribution, rewrite-depth
distribution, case study) is provided in `figures/` together with the plotting scripts.

---

## Data Availability

All benchmark datasets and the retrieval corpus are public and distributed by their
original providers. Derived artifacts (splits, predictions, trajectories) are released
in this repository under the licenses of their original sources. See the Data
Availability Statement in the manuscript for full details.

---

## License

Code: see `LICENSE`. Data: inherited from the respective dataset providers.
