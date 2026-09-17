# G2F Figure 5 workflow

Selected, non-redundant files from the supplied v38/v40 G2F interpretability
workflow are included here:

- preflight and locked shared contracts;
- record-level GradientSHAP and background integrated-Hessian exporters;
- runtime benchmark and Slurm launchers;
- final assembly/plotting code and the supplied final v40 plotting script;
- locked candidate/annotation tables and the focused CPU identity test.

This directory does not retrain GEPNet, rerun HSS selection, or compare GEPNet
with another prediction model. It requires the full model-ready G2F inputs and
trained checkpoint expected by the supplied scripts.

```bash
PYTHON_BIN=python bash tests/run_g2f_fig5_v38_pre_submit.sh
bash scripts/submit_g2f_fig5_v38_benchmark.sh
bash scripts/submit_g2f_fig5_v38.sh
```

The pre-submit command compiles the selected sources, checks the required
model/data artifacts, runs the focused CPU identities and performs a static
plot assembly. It therefore also needs the external prepared G2F data and a
PyTorch environment. Formal attribution additionally requires CUDA.
