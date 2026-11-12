# Octahedral Fibrous Constitutive Model

This repository accompanies *An Octahedral Fibrous Constitutive Model for Heart Valve Mechanics and Function*. It contains the FEBio implementation of the octahedral material model, the finite element model updating (FEMU) calibration workflow, and the mitral valve simulation inputs.

| Directory | Contents |
| --- | --- |
| [plugin](plugin/README.md) | C++ material plugin, CMake build, and compiled Intel macOS library |
| [calibration](calibration/README.md) | Python calibration driver, five single-element FEBio models, and digitized experimental curves |
| [simulations/mitral_valve](simulations/mitral_valve/README.md) | Four mitral valve cases and their mesh and material-axis files |

Load the [material plugin](plugin/README.md) into FEBio before running the [calibration driver](calibration/calibration_driver.py) or valve models. You can run the valve cases directly with their supplied material parameters.
