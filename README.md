# Hierarchical Causal Models

This is the original Python code for building hierarchical causal models and drawing samples from them. To run the Project STAR experiments, start with the [AI-vidence README](https://github.com/AI-vidence/hierarchicalcausalmodels#project-star-check-table-5-first). That repo has the STAR data, scripts, and saved Table 5 results.

## Try the original library

Install [uv](https://docs.astral.sh/uv/), then run:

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

The notebooks in [data/table](data/table/) cover the original observational, interventional and real-data examples. Open each notebook from its own folder so it can find its data. Some notebooks need files that are not in this repo. [refs/hcm_former](refs/hcm_former/) contains the Weinstein–Blei supplement.

## Rebuild the earlier figures

The notebook, saved results, and plotting scripts are in [this older version of the repo](https://github.com/janisaiad/hierarchicalcausalmodels/tree/3db148c9ce6a3dd169986836a431cbf44311c382/refs/paperjrss). Clone it into a new folder. The script writes plots to `refs/paperjrss/Fig/`.

```bash
git clone https://github.com/janisaiad/hierarchicalcausalmodels.git hcm-figures
cd hcm-figures
git switch --detach 3db148c9ce6a3dd169986836a431cbf44311c382

MPLBACKEND=Agg uv run --no-project --python 3.13 --with numpy --with matplotlib \
  python refs/paperjrss/make_performance_figures.py
```

The script writes `synthetic_hcm_convergence_rmse.pdf` and `.png`. It compares within-unit regression with pooled OLS using 40 observations per group and 25–800 groups. Those are not the settings in the published Figure 4. The saved GPU runs also used different hardware and a different test from Figure 5. See the [notebook](https://github.com/janisaiad/hierarchicalcausalmodels/blob/3db148c9ce6a3dd169986836a431cbf44311c382/refs/paperjrss/paper_reproduction.ipynb) for the settings used in these runs.

This version also has a script for the earlier STAR plots. It uses the student data grouped by class and the saved v2 fit to draw the score plots and graphs. Run it on Linux:

```bash
uv sync --python 3.13
MPLBACKEND=Agg PYTHONPATH=examples/STAR uv run --no-sync python examples/STAR/star_make_paper_ready_figures.py
```

[MIT license](LICENSE).
