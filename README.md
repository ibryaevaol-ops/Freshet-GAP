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

Prepared feature arrays used in the experiments. Motor arrays are in `motor/`; `ieee_env_fundnorm.npz` and `susu_env_fundnorm.npz` contain the IEEE and SUSU features, labels and recording metadata.


## Data sources

- Motor: [Jung et al.](https://doi.org/10.1016/j.dib.2023.108952)
- IEEE broken rotor bar data: [IEEE DataPort](https://doi.org/10.21227/fmnm-bn95)
- SUSU-IMMF: [Zenodo](https://doi.org/10.5281/zenodo.23046466)
