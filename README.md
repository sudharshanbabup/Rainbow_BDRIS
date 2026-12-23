# Rainbow BD-RIS

Python simulation code for a wideband BD-RIS that senses a sector and serves users within one OFDM symbol.

## Requirements

Python 3.10 or newer, `gcc`, and

```
pip install torch numpy
```

## How to run

```
mkdir results
cd code
python test_core.py                  # quick check of the model
python main_v11.py                   # main comparison of all schemes
```

All results are written to `results/`. `main_v11.py` skips finished cases, so it can be stopped and restarted (delete any `.lock` file left in `results/v11` first).

Other studies, run from `code/`:

| Command | Study |
|---|---|
| `python experiments.py E2 120` | arc length versus group size |
| `python experiments.py E4 120` | bandwidth and capacitance range |
| `python queue2_v11.py` | gain maps, group size, losses, quantization (after `main_v11.py`) |
| `python tail_v11.py v11/prop32_e0.5.pt - circuit prop 200 qpsk` | bounds for single random symbols (after `main_v11.py`) |
| `python dense_v5.py`, `python grid_v9.py`, `python fine_v9.py fresh` | effect of the design grid and new channel drops |
| `python robust.py designs` | designs needed by the next two rows |
| `python robust.py <name>` | `csi`, `csi_margin`, `tolerance`, `calibration`, `losses`, `lossaware`, `reflect`, `doppler`, `multitarget`, `convergence` |
| `JOB=sweep python robust_v4.py` | comparison with a beam sweep |
| `python meta.py 120` | learned starting point |

## Main files

- `rainbow.py`: circuit model, channels, rate and Cramér-Rao bounds
- `solvers.py`: two-stage optimizer and reference schemes
- `fast_v11.py`, `kern_v11.c`: faster version of the same objective
