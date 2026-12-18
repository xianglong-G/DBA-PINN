**"Dual-Balancing Attention Mechanism for Physics-Informed Neural Network"**

## Introduction
This repository contains the code and data for the research paper titled "Dual-Balancing Attention Mechanism for Physics-Informed Neural Network" published in *Engineering Computations*. The paper proposes an enhanced version of the Physics-Informed Neural Network (PINN), known as DBA-PINN, which addresses the gradient imbalance between the PDE residual loss and the condition-fitting losses and improves the predictive capabilities of PINNs.


## Abstract
- Purpose
This paper aims to address the two core bottlenecks of the dominance of PDE residual loss
and gradient vanishing faced by Physics-Informed Neural Network (PINN) in solving complex
partial differential equations (PDEs), by proposing a novel Dual-Balancing Attention PhysicsInformed
Neural Network (DBA-PINN).

- Design/methodology/approach
The DBA-PINN proposed in this paper is constructed with a dual-balancing mechanism,
which achieves the inter-balance between the PDE residual loss and condition-fitting losses,
as well as the intra-balance across various initial and boundary conditions. As a complement
to this mechanism, an attention module for dynamic reweighting of input features is further
integrated into the framework, which significantly improves the representational capacity and
adaptability of the model in complex physical modeling tasks.

- Findings
The proposed DBA-PINN consistently achieves lower prediction errors than both vanilla
PINN and the Dual-Balancing PINN (DB-PINN) across all benchmark PDEs.

- Originality/value
Numerical experiments in this paper confirm that, in terms of L2 relative error and mean
absolute error, DBA-PINN outperforms vanilla PINN by one to two orders of magnitude and
the advanced DB-PINN by several-fold to approximately one order of magnitude. A comprehensive
ablation study on the three-dimensional (3D) Poisson equation further quantifies
the individual contribution of each component, verifying its superior performance in complex
physical modeling. 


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
  
