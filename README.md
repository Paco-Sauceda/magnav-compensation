# MagNav demo: removing an aircraft's own magnetic field

Demo for our *Quantum Sensing* talk (Quantum Computing, Prof. Glauner, DIT, 9–10 Jan 2027).
Question: **can a neural network clean a cabin magnetometer better than the standard physics model (Tolles–Lawson)?**

## Results (held-out flight line, never seen in training)

| Method | RMSE vs tail reference (nT) | Notes |
|---|---|---|
| Offset only | **950** | naive baseline: subtract the mean interference |
| Tolles–Lawson | **114** | 18-term physics model, fluxgate D, least squares |
| Neural net (alone) | **94** | 5 seeds: 93–124. One seed is *worse* than TL, so it isn't reliable on its own |
| **Tolles–Lawson + NN** | **62** | NN learns what TL misses. 5 seeds: 59–77, and every seed beats TL |

**Takeaway:** physics first, ML on top. The hybrid cuts TL's error by roughly 45 %, but the network alone doesn't beat physics reliably. This matches the physics-plus-ML (hybrid) approach of the MagNav challenge work by DAF–MIT; check the paper before quoting it.

Figures (in `figures/`):
- `fig1_interference_vs_heading.png`: the aircraft field swings by about 3,000 nT with heading. This is *why* compensation is needed.
- `fig2_test_window.png`: 10 minutes of the test line. Top: compensated Mag 2 against the Mag 1 reference. Bottom: the error of each method.
- `fig3_rmse.png`: the summary bar chart for the slide.

## Setup

- **Data:** DAF–MIT MagNav open flight data, flight **Flt1003** (29 Jun 2020, Cessna Grand Caravan, Ontario, 10 Hz).
- **Target:** `y = mag_2_uc − mag_1_c`. Mag 2 sits in the front cabin, close to the avionics. Mag 1 is on the tail stinger and already compensated, so it is the clean reference. Earth's field, the crustal anomaly and the diurnal variation are (almost) common to both sensors and cancel in the difference; what is left is the aircraft's own field.
- **Split:** by flight line, never at random, because neighbouring 10 Hz samples are nearly identical and a random split leaks.
  - train: 1003.02 + first 80 % of 1003.04 (Eastern Ontario, 400 m and 800 m)
  - validation: last 20 % of 1003.04. All model choices (fluxgate, ridge, NN size and regularisation) are made here.
  - **test: 1003.08 (Renfrew, 400 m). It is a different area and was used once, at the end.**
  - 1003.10 is withheld by the dataset authors and is not in the public file.
- **Cleaning:** 162 samples removed (Mag 2 dropouts on line 1003.01, as the readme warns, plus a 1 s margin around each). This is the spike near t = 0 in the first plots.
- **Tolles–Lawson:** direction cosines from a vector fluxgate (low-passed at 1 Hz). Permanent (3) + induced (6) + eddy-current (9) terms, fit by least squares with an intercept. Fluxgate D won on validation.
- **NN inputs:** the TL terms, attitude, rotation rates, sin/cos of heading, and the aircraft's current and voltage sensors. **Time, position and altitude are excluded** so the model can't memorise *where* it is. sklearn MLP, chosen from a 36-config grid on validation, then trained with 5 seeds and averaged.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
curl -L -o data/Flt1003_train.h5 "https://zenodo.org/api/records/12723700/files/Flt1003_train.h5/content"   # 123 MB
.venv/bin/python -I src/run.py       # ~5 min on a laptop → results/metrics.json
.venv/bin/python -I src/figures.py   # → figures/*.png
```

## Limits (say these before someone asks)

- One flight, one cabin sensor, one test line. Other flights or sensors (Mag 3–5) may behave differently.
- Mag 1 is a *reference*, not ground truth: it has its own (small) error and was compensated by the vendor.
- Lower RMSE is not the same as a better *position*. Map matching (MagNav.jl) would be the next step.
- Minutes 35–37 of the test window show ~100 nT fast oscillations that no model removes. This is probably an electrical source we don't have a sensor for.

## Data licence and citation

The data is public domain (17 U.S.C. 105) and also covered by the Air Force Acceptable Use Agreement (non-profit education is allowed). **Don't redistribute the `.h5` files**: each person downloads them from Zenodo. Cite the dataset as:

> DAF-MIT AIA Open Flight Data for Magnetic Navigation Research, provided by the United States Air Force pursuant to Cooperative Agreement Number FA8750-19-2-1000 (2020). Gnadt et al., *Signal Enhancement for Magnetic Navigation Challenge Problem*, arXiv:2007.12158.
