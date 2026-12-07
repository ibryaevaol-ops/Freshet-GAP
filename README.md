# Fréchet-GAP

Code and prepared feature arrays for the Motor and IEEE → SUSU experiments.

## Contents

- `motor.py` — Motor method and competitor implementations.
- `susu.py` — IEEE → SUSU experiment.
- `susu_baselines.py` — SUSU one-class and NC-TTDA baselines.
- `frechet_gap_core_v4.py`, `nc_ttda_core.py` — shared implementations.
- `data/` — feature arrays, labels and recording metadata.

## Run

```bash
pip install -r requirements.txt
python motor.py
python susu.py
python susu_baselines.py
```

Results are saved to `results_motor/` and `results_susu/`.

## Motor competitors

OC-SVM uses an RBF kernel (`gamma="scale"`, `nu=0.05`) and up to 2,000 healthy fit samples. Isolation Forest uses 200 trees. Remaining scikit-learn parameters use defaults. NC-TTDA uses 20 source-only Optuna trials, the five best models, two PCA components per model and mean distance to five nearest neighbors. Thresholds are calibrated on healthy target calibration data.

## SUSU split

Each of the nine regimes is held out in turn. The other eight regimes provide 7,408 healthy adaptation windows and 400 healthy validation windows. Threshold calibration follows the experiment-specific procedure described in the paper.

## Data sources

- Motor: [Jung et al.](https://doi.org/10.1016/j.dib.2023.108952)
- IEEE broken rotor bar data: [IEEE DataPort](https://doi.org/10.21227/fmnm-bn95)
- SUSU-IMMF: [Zenodo](https://doi.org/10.5281/zenodo.23046466)
