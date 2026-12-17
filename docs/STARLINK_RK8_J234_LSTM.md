# Starlink RK8-J234-LSTM

[Open notebook in Colab](https://colab.research.google.com/github/tanerjn/satnav/blob/main/notebooks/tensorflow/starlink_rk8_j234_lstm.ipynb). Use a fresh runtime, optionally GPU, and Run all. Default NORAD 44714; change NORAD to another satellite with both required files: data/starlink/processed/<NORAD>/tle_catalog.csv and results/starlink/<NORAD>/phase1_corrected/sgp4_per_forecast.csv.

Forecast horizons 240 seconds (4 minutes), 1, 6, 12, 24 hours are selected from existing forecast records; absent horizons are not fabricated. Numerical propagation starts from source SGP4 Cartesian state at forecast origin, not mean Keplerian elements. RK4 uses 30-second steps; RK8 uses SciPy DOP853. The shared ISS force model is reused with fixed TEME z-axis approximation; no explicit drag or maneuvers. SGP4 retains its native drag approximation. Reference is later TLE propagated to exact target, not independent truth.

Eight irregular historical observations (plus one predecessor) use Cartesian states, six RTN differences between successive TLE predictions at common epoch, BSTAR, mean motion, eccentricity, inclination, epoch gap, publication delay, observation age and horizon (20 features). All TLEs in history are published by origin. Historical differences are TLE update discrepancies, not OEM truth residuals. Chronological 60/20/20 origin cutoffs shared across horizons; training and validation labels must be published before next split. All methods share eligible cases within horizon. At least ten cases per split required. Small samples still imply substantial uncertainty.

Separate horizon-specific stacked LSTMs (32/16 units, dropout 0.1, dense 32, six outputs) correct RK8-J234 and SGP4 in target baseline RTN. Training-only normalization; residual RMS scaling preserves zero. Validation selects alpha from 0,.25,.5,.75,1; raw and gated predictions both reported on test. Alpha zero falls back to baseline but does not guarantee test improvement for nonzero alpha. No test-based selection.

Outputs under results/tensorflow/starlink/<NORAD>/rk8_j234_lstm include config.json, propagation_failures.csv, insufficient_samples.csv, validation.csv, test_metrics.csv, test_per_forecast.csv, model/scaling/history files and plot. Timings exclude historical feature generation and initial state construction; not complete onboard latency. SGP4 force evaluations not applicable (recorded as zero). Repeated runs overwrite outputs. Numerical propagation can be slow for long horizons. This implementation has not been executed end-to-end; no performance claims yet.

The 240-second horizon is generated at existing forecast origins using the latest available source TLE and a later-published reference TLE within three hours of the exact target epoch. The reference is propagated to the target, not an observed four-minute state. Origins without eligible references are skipped. This differs from the ISS OEM experiment.


## Six-month atmospheric drag experiment (completed)

[Run 49981537982](https://github.com/tanerjn/satnav/actions/runs/49981537982) completed all five satellites (44714, 45532, 45695, 45755, 46563), five horizons and 13 methods. This extends the earlier no-drag experiment with RK8-J234-Drag, RK8-J234-Drag-LSTM and its gated variant. The nominal co-rotating exponential atmosphere uses density 2e-13 kg/m³ at 550 km, scale height 60 km and Cd A/m = 0.02 m²/kg; these are not calibrated spacecraft parameters.

Mean percentage RMSE reductions (equal satellite weights, positive is better), recalculated from the run logs:

| Horizon | Drag vs J234 position | Drag vs J234 velocity | Drag-LSTM vs no-drag LSTM position | Drag-LSTM vs no-drag LSTM velocity |
|---|---:|---:|---:|---:|
| 240 s | 0.000% | -0.001% | 0.000% | -0.001% |
| 1 h | 0.063% | 0.072% | 0.792% | 0.764% |
| 6 h | 2.755% | 2.764% | 0.918% | 0.893% |
| 12 h | 6.865% | 6.869% | 1.418% | 1.402% |
| 24 h | 13.470% | 13.458% | 4.930% | 5.033% |

At 24 h, drag improves both metrics for all five satellites; drag-LSTM also improves on no-drag LSTM for all five. The combined drag-LSTM reduces mean position/velocity RMSE relative to J234 by 16.01% / 16.07%. Drag-LSTM beats SGP4 at 24 h for 45532 and 45695, but not the other three. LSTM does not reliably improve the drag baseline: for 44714 at 12 h, position RMSE rises from 6.896 km (drag) to 15.935 km (drag-LSTM). Retain drag, investigate calibrated coefficients and improve residual learning. Later TLEs are proxy references, not independent truth. See [original mixed results](STARLINK_MIX_RESULTS.md) and the linked run artifacts.
