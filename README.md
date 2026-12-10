# Hierarchical Causal Models

This branch contains the original Python implementation for specifying and sampling hierarchical causal models. For the Project STAR paper, start with the [reproduction guide on AI-vidence](https://github.com/AI-vidence/hierarchicalcausalmodels#project-star-check-table-5-first). The STAR data, exporter and saved Table 5 run are in that checkout, not on this branch.

## Try the original library

With [uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/janisaiad/hierarchicalcausalmodels.git hcm-legacy
cd hcm-legacy
uv sync --python 3.13
uv run --no-sync python - <<'PY'
from hierarchicalcausalmodels.models.HSCM import HSCM

model = HSCM({"a"}, set(), {"a"}, set(), [1], {"a": lambda _: 1.0}, {})
assert model.sample_data() == {"a0": 1.0}
print("Sampled a0 = 1.0")
PY
```

The notebooks in [data/table](data/table/) cover the original observational, interventional and real-data examples. Start the kernel in the notebook's directory so the relative data paths resolve. Some notebooks use data outside this checkout. [refs/hcm_former](refs/hcm_former/) contains the Weinstein–Blei supplement.

## Rebuild the earlier figures

A separate [historical checkout](https://github.com/janisaiad/hierarchicalcausalmodels/tree/3db148c9ce6a3dd169986836a431cbf44311c382/refs/paperjrss) contains the reproduction notebook, benchmark records, and plotting scripts. Use a separate working directory because the scripts write into `refs/paperjrss/Fig/`.

```bash
git clone https://github.com/janisaiad/hierarchicalcausalmodels.git hcm-figures
cd hcm-figures
git switch --detach 3db148c9ce6a3dd169986836a431cbf44311c382

MPLBACKEND=Agg uv run --no-project --python 3.13 --with numpy --with matplotlib \
  python refs/paperjrss/make_performance_figures.py
```

The script writes `synthetic_hcm_convergence_rmse.pdf` and `.png`. It compares within-unit regression with pooled OLS using 40 observations per group and 25–800 groups. Those are not the settings in the published Figure 4. The saved GPU runs in this checkout use a different device and workload from Figure 5. See the [notebook](https://github.com/janisaiad/hierarchicalcausalmodels/blob/3db148c9ce6a3dd169986836a431cbf44311c382/refs/paperjrss/paper_reproduction.ipynb) for the historical configurations.

The same checkout includes an earlier STAR figure script. It reads the grouped student data and the saved v2 fit to draw the score and graph panels. Use the package environment on Linux for this step:

```bash
uv sync --python 3.13
MPLBACKEND=Agg PYTHONPATH=examples/STAR uv run --no-sync python examples/STAR/star_make_paper_ready_figures.py
```

[MIT license](LICENSE).
