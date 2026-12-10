# Hierarchical Causal Models

This repository contains the earlier HCM implementation and its original examples. For **the experiments and figures in the Project STAR paper**, use the [AI-vidence reproduction README](https://github.com/AI-vidence/hierarchicalcausalmodels/blob/main/README.md). This branch does not contain the STAR data, the STAR exporter, or the paper's factor evaluator.

## Reproduce the paper

The paper is [Scalable and Versatile Identification for Hierarchical Structural Causal Models: A New Look at Project STAR](https://arxiv.org/abs/2608.24500). Its historical code and saved results are available in a separate checkout:

```bash
git clone https://github.com/AI-vidence/hierarchicalcausalmodels.git hcm-paper
cd hcm-paper
git switch --detach 448377413c2593ca6458db0a774583fb96089b3d
uv sync --python 3.13
PYTHONPATH=examples/STAR uv run --no-sync python examples/STAR/star_export_lingam_bic_gaussian_artifacts.py
```

Use Linux for the paper checkout's CUDA-oriented dependency specification. The STAR exporter itself uses NumPy. It writes results into its checkout, so keep an untouched copy of the [historical receipt](https://github.com/AI-vidence/hierarchicalcausalmodels/blob/448377413c2593ca6458db0a774583fb96089b3d/examples/STAR/results/star_lingam_bic_gaussian_artifacts/ExactBIC_outcome_M/meta.json) for comparison. Follow the linked reproducibility guide for synthetic runs, graph generation, figures, and Table 5 checks.

The archived run matches the rounded Mathematics estimate, 36.80, but uses Gaussian score summaries while [§5.5 of the paper](https://arxiv.org/html/2608.24500v1#S5.SS5) describes a two-component mixture. The archived output is not verification of the mixture result. Compare both intervention means and audit the fitted factors before making a claim about the numerical estimate.

## Run the legacy examples in this repository

```bash
git clone https://github.com/janisaiad/hierarchicalcausalmodels.git hcm-legacy
cd hcm-legacy
uv sync --python 3.13
uv run --no-sync python - <<'PY'
from hierarchicalcausalmodels.models.HSCM import HSCM
model = HSCM({"a"}, set(), {"a"}, set(), [1], {"a": lambda _: 1.0}, {})
assert model.sample_data() == {"a0": 1.0}
print("HSCM smoke test passed")
PY
```

Python 3.13 is explicitly selected above for the legacy smoke test. This branch has no committed dependency lockfile. Save `uv pip freeze` when recording a run. The notebook collections under [data/table](data/table/) cover the earlier observational, intervention, and real-data examples. Use a notebook kernel from the environment above, with its working directory set to the notebook's directory. Some notebooks require data not tracked here. See [refs/hcm_former](refs/hcm_former/) for the Weinstein–Blei supplement notebooks, which are prior-work examples and not a rerun of this paper.

## License

[MIT](LICENSE).
