This repository contains code to relate the reflectance spectra of disordered photonic networks to their underlying structural properties. Both, the forward and inverse problems of structural color are implemented:

- **Forward problem:** Simulate reflectance spectra from network geometries using FDTD.
- **Inverse problem:** Infer structural order metrics from simulated reflectance spectra.

The theoretical background, equations, and applications are described in:

> [**From Rings to Resonance: Connecting Biophotonic Structural Color with Inverse Photonic Glasses**  
> *arXiv*](https://arxiv.org/abs/2608.25900)

In this publication, the code is applied to a dataset which is published on [**Zenodo**](https://zenodo.org/records/22253800).

## Repository Structure

**`fdtd_sims.py`**: Python code for electromagnetic finite-difference time-domain simulations of disordered photonic networks. 

**`fdtd_sims.ipynb`**: This notebook demonstrates the simulation workflow.

**`inverse_method.py`**: Python code for inversely linking reflectance spectra to the network structure.

**`inverse_method.ipynb`**: Notebook demonstrating the implementation of the inverse method.
