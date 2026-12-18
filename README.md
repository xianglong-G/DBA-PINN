**"Dual-Balancing Attention Mechanism for Physics-Informed Neural Network"**







## Implemented methods

The benchmark scripts implement the following variants:

- `0` — equal-weight baseline (vanilla PINN with equal loss weights);
- `DB_PINN_mean` / `DB_PINN_std` / `DB_PINN_kurt` — Dual-Balancing PINN using
  gradient mean, standard deviation, or kurtosis statistics;
- `DBA_PINN_mean` / `DBA_PINN_std` / `DBA_PINN_kurt` — DB-PINN augmented with the
  attention feature-gating module.
## Notes:
- `3POSS.py` runs the four-tier and component ablation studies for the 3D Poisson
  equation (PINN, PINN+Att, DB-PINN, DBA-PINN, and Welford/EMA variants).

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- SciPy
- Matplotlib
- pyDOE

```bash
pip install torch numpy scipy matplotlib pyDOE
```
  
