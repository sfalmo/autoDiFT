# autoDiFT

This repository supplements the following publication:

**Automatic differentiation in classical density functional theory: Techniques, tools, and tricks of the trade**  
*Florian Sammüller; [arXiv:2612.41036](https://arxiv.org/abs/2612.41036).*


## Instructions

A recent version of [Julia](https://julialang.org/downloads/) needs to be installed on your system (Julia 1.13.0 was used for development).

Launch the Julia interpreter within this directory and type `]` to enter the package manager.
Activate the environment and install the required packages as follows:

```julia
activate .
instantiate
```

Type backspace to exit the package manager.
Start Jupyter:

```julia
using IJulia
jupyterlab(; dir=pwd())
```

This should open JupyterLab in your browser where you can navigate to `autoDiFT.ipynb`.
