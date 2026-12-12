# Do Deeper Layers Explain Better?

[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-deeper--layers--lid--bert-blue)](https://huggingface.co/datasets/kanekiii/deeper-layers-lid-bert)
[![Interactive demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Layer--wise%20LID-blue)](https://huggingface.co/spaces/kanekiii/deeper-layers-lid)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FBigData66926.2025.11402387-informational)](https://doi.org/10.1109/BigData66926.2025.11402387)


Code for the IEEE BigData 2025 paper:

> **Do Deeper Layers Explain Better? An LID-Based Study of Transformer Explainability**
> Nikolaos Roufas, Athanasios Kanavos, Ioannis Karamitsos, Khalil Al-Hussaeni, Manolis Maragoudakis
> *2025 IEEE International Conference on Big Data (BigData)*
> DOI: [10.1109/BigData66926.2025.11402387](https://doi.org/10.1109/BigData66926.2025.11402387)

The paper studies how the representational complexity of BERT evolves with depth, measured by
**Local Intrinsic Dimensionality (LID)** of the `[CLS]` embedding at every layer, and how it relates to
attribution-based explanations (SHAP, Integrated Gradients).

<p align="center">
  <img src="results/figures/fig1_lid_across_layers.png" width="850" alt="LID across BERT layers">
  <br><em>Layer-wise LID of <code>bert-base-uncased</code> on 20 Newsgroups (Fig. 1 in the paper).</em>
</p>

## Repository layout

```
.
├── src/
│   └── bert_lid_analysis.py        # full pipeline: data → [CLS] embeddings → LID → attributions → plots
├── results/
│   ├── lid_scores_by_layer.csv     # LID per layer (Table I, LID column)
│   ├── analysis_results.json       # everything the run produced
│   └── figures/
│       ├── fig1_lid_across_layers.png
│       └── summary_metrics.png
├── requirements.txt                # exact versions used for the results above
├── CITATION.cff
└── LICENSE
```

## Setup

Tested with Python 3.10.

```bash
git clone https://github.com/NikolasRoufas/Deeper-Layers-Explain-Better.git
cd Deeper-Layers-Explain-Better
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is used automatically if available; the LID part runs comfortably on CPU.

## Running

From the repository root:

```bash
python src/bert_lid_analysis.py
```

This will:

1. Load 500 documents from the 20 Newsgroups training split (headers, footers and quotes removed).
2. Pass them through pretrained `bert-base-uncased` (no fine-tuning) and extract the `[CLS]` vector
   from all 13 hidden states (embedding layer + 12 encoder layers).
3. Estimate LID per layer with the k-NN maximum-likelihood estimator (k = 20), averaged over samples.
4. Run SHAP and Integrated Gradients on a small sample.
5. Write `results/analysis_results.json`, `results/lid_scores_by_layer.csv` and the plots in `results/figures/`.

The components can also be used on their own:

```python
import sys; sys.path.append("src")
from bert_lid_analysis import BERTAnalyzer, LIDCalculator

analyzer = BERTAnalyzer("bert-base-uncased")
texts, labels = analyzer.load_data("20newsgroups", max_samples=500)   # also: "imdb", "ag_news"
reps = analyzer.extract_representations(texts)                         # {layer: (n, 768) array}
lid = analyzer.compute_lid_scores(reps)                                # {layer: mean LID}
```

## Results

LID per layer from the included run (`results/lid_scores_by_layer.csv`):

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **LID** | 14.53 | 17.93 | 18.88 | 19.37 | 19.76 | 21.17 | 21.81 | 19.02 | 19.92 | 20.02 | 21.35 | 22.78 |

LID rises by about 57% from layer 1 to layer 12, with a dip at layer 8. Its Pearson correlation with
layer depth is r = 0.772 (`lid_layer_correlation` in `analysis_results.json`).

Layer 0 is reported as `null`: the `[CLS]` vector at the embedding layer is the same for every input
(token + position 0 + segment embedding), so all neighbour distances are zero and LID is undefined.
It is excluded from the analysis, as in the paper.

## Data on Hugging Face

The layer-wise LID results in `results/` are also available as a Hugging Face dataset, with a re-computation report:
[kanekiii/deeper-layers-lid-bert](https://huggingface.co/datasets/kanekiii/deeper-layers-lid-bert).
An interactive view of the results and of the LID estimator is at
[kanekiii/deeper-layers-lid](https://huggingface.co/spaces/kanekiii/deeper-layers-lid).

```python
from datasets import load_dataset
lid = load_dataset("kanekiii/deeper-layers-lid-bert", split="train").to_pandas()
```

## Scope and reproducibility notes

This repository contains the code that produced the **layer-wise LID results** (Fig. 1 and the LID
column of Table I). These values are deterministic: the randomly initialised classification head does
not affect the hidden states.

The following parts of the paper are **not produced by this code**:

- **Per-layer SHAP scores** (Fig. 2 and the SHAP column of Table I), and therefore the LID–SHAP
  correlation. The script computes a single, model-level SHAP summary rather than one per layer.
- The **k-sensitivity check** (k = 10, 20, 30) and the **Spearman / significance tests**.

Please also note the following about the included run and the current implementation:

- In `results/analysis_results.json`, SHAP did not complete and the script used its fallback
  (`"method": "fallback_confidence"`, the mean max-softmax probability of the untrained head).
  The Integrated Gradients value `0.1` is the script's placeholder for a failed run; as stated in the
  paper, IG could not be computed.
- Distances for LID are Euclidean on the raw `[CLS]` vectors.
- The first 500 training documents are used (not a stratified sample), with texts truncated to
  1,000 characters and 512 tokens.
- SHAP / IG subsets are drawn with `np.random.choice` without a fixed seed.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{roufas2025deeper,
  title     = {Do Deeper Layers Explain Better? An {LID}-Based Study of Transformer Explainability},
  author    = {Roufas, Nikolaos and Kanavos, Athanasios and Karamitsos, Ioannis and
               Al-Hussaeni, Khalil and Maragoudakis, Manolis},
  booktitle = {2025 IEEE International Conference on Big Data (BigData)},
  year      = {2025},
  publisher = {IEEE},
  doi       = {10.1109/BigData66926.2025.11402387}
}
```

## References

- L. Amsaleg et al., "Estimating Local Intrinsic Dimensionality," *KDD*, 2015.
- S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," *NeurIPS*, 2017.
- M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic Attribution for Deep Networks," *ICML*, 2017.
- J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," *NAACL*, 2019.

## License

[MIT](LICENSE)
