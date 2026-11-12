# Material parameter calibration

[The FEMU driver](calibration_driver.py) fits the octahedral material model to five displacement-controlled protocols using one-element FEBio simulations, JAX stress calculations, and an Adam-based optimizer. The fixed fiber volume fraction is 0.1 and both fiber prestretches are 1.0.

For each protocol, the optimizer adds a unit-weight penalty for out-of-plane stress to the in-plane stress loss. It divides the mean squared predicted `P33` by the average of the two experimental in-plane mean squared stresses. The traction-free target is `P33 = 0`.

## Inputs

The five `biaxBaseDC_*.feb` decks cover biaxial loading (`biax`), pure shear in both directions (`shear_x`, `shear_y`), and constrained uniaxial stretching in both directions (`uax_cx`, `uax_cy`). The [data directory](data/data_disp_ctrl/) contains a pair of digitized curves for each protocol, with `_circ` and `_rad` denoting the circumferential and radial directions. The driver interpolates the data for comparison with simulated first Piola–Kirchhoff stress.

Data source: Ross, C., Laurence, D., Wu, Y., and Lee, C.-H. (2019). *Biaxial Mechanical Characterizations of Atrioventricular Heart Valves*. Journal of Visualized Experiments, 146, e59170. DOI 10.3791/59170.

## Run

Put `febio4` on your PATH and configure it to load the [plugin](../plugin/README.md). From the repository root, create a Python environment and run the driver from the calibration directory so its relative paths resolve.

```sh
cd calibration
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jax optax numpy pandas scipy matplotlib pyvista trimesh meshio rich
python calibration_driver.py
```

The driver defines the starting vector in the order `theta, delta, Ea, Ed, ma, md, En, nu`. The two angles are in radians and are converted to `alpha_1 = sin(theta) cos(delta)` and `alpha_2 = sin(theta) sin(delta)` before passing the parameters to FEBio. The driver writes `optimized_params.json` at FE refresh iterations and overwrites it with the final parameter set after rerunning all five protocols at those parameters. The loss from those fresh solves is recorded in `calibration_log.log`.
