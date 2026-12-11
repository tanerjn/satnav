# TensorFlow experiments in Google Colab

Open https://colab.research.google.com/ and choose File > Open notebook > GitHub. Enter tanerjn/satnav and select a notebook below. Alternatively use the direct links:

- [ISS](https://colab.research.google.com/github/tanerjn/satnav/blob/main/notebooks/tensorflow/iss_experiments.ipynb)
- [Starlink](https://colab.research.google.com/github/tanerjn/satnav/blob/main/notebooks/tensorflow/starlink_experiments.ipynb)
- [Orbcomm](https://colab.research.google.com/github/tanerjn/satnav/blob/main/notebooks/tensorflow/orbcomm_experiments.ipynb)

Select Runtime > Change runtime type > CPU or GPU, then Runtime > Run all. The setup cell clones the repository into /content/satnav and installs sgp4; Colab normally includes TensorFlow, pandas and NumPy. If the clone already exists, run !git -C /content/satnav pull before importing modules in a fresh runtime. Private repositories require authorized access; do not paste credentials into notebook cells.

## Execution order

1. ISS: uses existing data/iss/processed/nasa_iss_states.csv. If missing, run the existing prepare_iss_dataset.py from the repo root. The notebook evaluates 240-second teacher-forced predictions, with two-body RK4 as baseline.
2. Starlink: defaults to 44714. Edit NORADS to include other processed satellites. Requires data/starlink/processed/<NORAD>/tle_catalog.csv and results/starlink/<NORAD>/phase1_corrected/sgp4_per_forecast.csv.
3. Orbcomm: defaults to 41179–41183, using equivalent paths under orbcomm. Missing inputs are reported. Only existing eligible forecast horizons are evaluated. To regenerate cases, use the existing corrected Phase 1 script with --catalog-root data/orbcomm/processed --results-root results/orbcomm --norads 41179 41180 41181 41182 41183 --horizons-hours 1 6 12 24 72 (run from repository root). For Starlink use the default roots.

Each notebook runs direct and residual ELM (QR and SVD, positive ridge) and direct and residual LSTM (Adam). Edit HIDDEN, RIDGE, EPOCHS, SEQUENCE, MODELS, MODES and SOLVERS in the configuration cell. Start with one satellite on CPU. ELM uses float64; LSTM uses default Keras float32. The models share historical sequences; ELM flattens them. TLE sequences contain epoch age and publication lag. No TLE published after the origin is used as input.

## Outputs

Results are under /content/satnav/results/tensorflow/<family>/metrics.csv and per-forecast CSVs in satellite/model subfolders. Re-running the same configuration overwrites outputs. Download results before disconnecting, e.g. in a new cell:

```python
import shutil
from google.colab import files
shutil.make_archive('/content/tensorflow_results','zip','/content/satnav/results/tensorflow')
files.download('/content/tensorflow_results.zip')
```

## Scientific scope

Chronological 70/30 exploratory validation, training-only normalization, publication cutoff on TLE training labels. TLE references are later SGP4 estimates, not independent truth. ISS uses OEM operational ephemerides. Position RMSE is Euclidean 3D RMSE in km; velocity RMSE in km/s. The sequence eligibility filter changes the sample set compared with earlier experiments. Fixed hyperparameters are used; if selecting configurations on validation, reserve an independent test period before making final claims. Timing includes model fit and prediction, not isolated solver or inference timing. GPU may not accelerate float64 QR/SVD. The notebooks do not yet implement batch WLS integration, independent test selection, full FLOP/memory profiling, or ISS multi-hour open-loop forecasts. They have not been executed in Colab yet.
