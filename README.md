# Octahedral Fibrous Constitutive Model

This repository accompanies [An Octahedral Fibrous Constitutive Model for Heart Valve Mechanics and Function](https://doi.org/10.1016/j.jmbbm.2026.107732). It contains the FEBio implementation of the octahedral material model, the finite element model updating (FEMU) calibration workflow, and the mitral valve simulation inputs.

| Directory | Contents |
| --- | --- |
| [plugin](plugin/README.md) | C++ material plugin, CMake build, and compiled Intel macOS library |
| [calibration](calibration/README.md) | Python calibration driver, five single-element FEBio models, and digitized experimental curves |
| [simulations/mitral_valve](simulations/mitral_valve/README.md) | Four mitral valve cases and their mesh and material-axis files |

Load the [material plugin](plugin/README.md) into FEBio before running the [calibration driver](calibration/calibration_driver.py) or valve models. You can run the valve cases directly with their supplied material parameters.

## Cite this work

If you use this data or code for academic research, please cite the associated paper. Page and DOI details will be added when available.

```
@misc{parvez2026octahedralfibrousconstitutivemodel,
      title={An Octahedral Fibrous Constitutive Model for Heart Valve Mechanics and Function}, 
      author={Nishan Parvez and Prashant K. Purohit and Wensi Wu},
      year={2026},
      eprint={2606.04234},
      archivePrefix={arXiv},
      primaryClass={q-bio.TO},
      url={https://doi.org/10.1016/j.jmbbm.2026.107732}, 
}
```
