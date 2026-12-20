# iML 26/27 – Exercise 3: Limitations of Feature Effect Methods

Trains an MLP on two regression datasets ([diamonds](https://www.openml.org/d/46923), [Pakistan crop yields](https://www.openml.org/d/48267)) and compares feature effect methods:
PFI, LOCO, PDP, ICE and ALE. I did not construct the cases on synthetic data, but used real datasets and looked at the results of the methods. 
From these results, I explain where the methods disagree or mislead, and which violated assumption causes it.

## Approach

1. **Model.** One MLP per dataset, tuned by random search with cross-validation on a 70 % training split.
2. **Methods.** PFI, LOCO, PDP, ICE and ALE, all computed for the tuned model on (a random subset of) the 30 % test split.

## Setup

Install the package with [uv](https://docs.astral.sh/uv/) and run the experiment from the repository root:

```bash
uv sync
uv run python scripts/run_experiment.py
```

The first run downloads both datasets from OpenML and caches them in `data/`. The script prints its progress per dataset (data, random search, fit quality, plots) and saves all plots to `results/<dataset>/`. The random search and LOCO refit the MLP many times, so a full run takes several minutes.

The plots shown in the results below are included in `results/`. A rerun overwrites them. All random steps (data split, random search, model training, sampling) use a fixed seed, so a rerun should reproduce the same plots, up to small numerical differences between machines.

## Results

### Pakistan crops: high PFI does not mean the feature adds information

**TL;DR:** PFI ranks `crop_group` as the most important feature, but LOCO shows it is almost useless. Each of the crops belongs to exactly one crop group, so it doesn't add information once the model knows `crop`.


PFI shuffles `crop_group` independently of `crop` and creates rows that never occur in the data, e.g. "wheat, group = sugar". The model's predictions on these rows are far off, which inflates PFI. LOCO refits the model without the feature, and `crop` still carries the same information.

- PFI measures how much the model *relies* on a feature, not how much information the feature adds.
- LOCO ≈ 0 does not mean a feature is irrelevant, only that other features already carry its information.

<p>
  <img src="results/pak_crops/pfi.png" alt="PFI on Pakistan crops: crop_group ranks first" width="49%">
  <img src="results/pak_crops/loco.png" alt="LOCO on Pakistan crops: crop_group is about 0" width="49%">
</p>

### Pakistan crops: the average effect describes almost no crop

**TL;DR:** The PDP for `log_area_ha` is bell-shaped and stays between about −500 and +2 500 kg/ha. The ICE curves spread from about −18 000 to about +55 000 kg/ha and do not follow the same bell shape.

For some rows the predicted yield rises with the harvested area, for others it falls, so the average is small and has a shape that only few rows actually follow. This happens when the feature interacts with other features. Averaging the ICE curves per crop group shows that here it interacts with `crop_group`: the yield of sugar, root/tuber, vegetable and fibre crops rises with the area, while it falls for pulse, cereal, tree nut, fruit and stimulant crops. Sugar alone reaches about +20 000 kg/ha, so its 41 rows lift the overall PDP considerably.

- The PDP only shows a feature's effect if the model is additive in that feature. Here the per-group curves rise for
  some crop groups and fall for others, so the bell describes almost none of them.

<p>
  <img src="results/pak_crops/pdp.png" alt="PDP on Pakistan crops: log_area_ha is bell-shaped" width="70%">
</p>
<p>
  <img src="results/pak_crops/ice.png" alt="ICE on Pakistan crops: individual curves for log_area_ha spread in opposite directions" width="90%">
</p>
<p>
  <img src="results/pak_crops/pdp_log_area_ha_by_crop_group.png" alt="PDP of log_area_ha per crop group: some groups rise, others fall" width="60%">
</p>

### Diamonds: longer diamonds look cheaper, even with ALE

**TL;DR:** Both PDP and ALE say that the price falls with the length `x`, by about 4 000 dollars across its range. The width `y` gets a strong positive effect instead, although length and width are almost identical for most diamonds (see the pair plot).

`x`, `y`, `z` and `carat` all measure the size of the stone and rise together in the data. The data therefore does not tell the model how to split the size effect between these features, and the model ended up with a negative effect for `x` and positive effects for `y`, `z` and `carat`. Both methods show this split:

- PDP sets `x` to a value while keeping `y` and `carat` fixed, which creates stones that do not exist (e.g. long but narrow).
- ALE only uses small changes of `x` around real rows and so avoids these extreme combinations. It still measures the change when only `x` moves and the other size features stay fixed, a direction the data barely covers.

**Takeaway:** ALE guarantees that it does not extrapolate far from the data, not that an effect is assigned to the right feature. With strongly dependent features, the effect of a single feature is not identifiable from the data.

<p>
  <img src="results/diamonds/pdp.png" alt="PDP on diamonds: x has a negative effect, y a positive one" width="49%">
  <img src="results/diamonds/ale.png" alt="ALE on diamonds: x still has a negative effect" width="49%">
</p>
<p>
  <img src="results/diamonds/pairplot.png" alt="Pair plot of the diamonds features: x, y, z and carat rise together" width="60%">
</p>

## Structure

- `iml_limitations/` – data loading, model, and plot functions
- `scripts/run_experiment.py` – fits the model and creates all plots
- `results/` – generated plots


## AI usage statement

I used Claude (Anthropic) as a coding assistant for this exercise. It helped with smaller, well-defined tasks: adding the progress prints to the experiment script, adjusting the figure sizes in this README, and reviewing the wording of the write-up. Claude choose the datasets, and I decided the model setup and the methods, and ran the experiments. For the analysis I proposed some hypothesis and asked Claude to be an adversarial "reviewer-2", that tries to debunk my analysis. I checked all AI-generated code and text before keeping it.
