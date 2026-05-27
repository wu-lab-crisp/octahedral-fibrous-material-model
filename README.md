# Octahedral Material Model for Soft Fibrous/Tissue Material
Code and data for the article [N. Parvez, P.K. Purohit, & W. Wu. A Microstructurally-Informed Constitutive Model for Heart Valve Mechanics and
Function].

# Organization of the code
In this repository, you will find:
1. `oct-fib-mat-model/`: FEBio plugin for the octahedral material model
2. `param-optimization-femu/`: Code and data for the parameter optimization of the material model using FEMU
3. `mitral-valve/`: FEBio input and some result files for the mitral valve case study

# Citation
If you use the code or data in this repository, please cite the following article: TBD

# User Guide:
## FEBio Plugin Compilation
To compile the FEBio plugin for the octahedral material model, follow these steps (provided here for MacOS, but similar steps can be followed for other operating systems):

```
cd oct-fib-mat-model
cd build
cmake ..
make
```

After successful compilation, you will find the plugin file (e.g., `libOctFibMatModel.dylib`) in the `build/lib` directory. You can import this plugin to FEBio from the GUI or by using `-import path/to/plugin` command line argument when running FEBio from terminal. 

NOTE: You may need to adjust the `CMakeLists.txt` file to specify the correct path to the FEBio SDK on your system. Make sure to set the `FEBIO_SDK_DIR` variable to the location of your FEBio SDK. It is typically located in the installation directory of FEBio assuming you chose the option to install the SDK during installation. A compiled version of the plugin is provided in the build directory for reference (compiled on `MacOS 26.5` for FEBio version `Dev v3.1.0.4246baa27`). Consult FEBio documentation for further instructions.

To use the material model in FEBio, use the GUI interface to select the material model from the list of available materials after importing the plugin. It should appear as `Octahedral Fibrous Material Model`. You can also specify the material model/parameters in the material section of the FEBio input file following the example code in `data-results`. 

## Parameter Optimization using FEMU
For parameter optimization using FEMU, run the `biax_femu_optimizer_trans_iso.py` script in the `param-optimization-femu/` directory. This script will perform the optimization and save the results in the `optimized_param_transverse_iso.log` file. The code for the isotropic material model optimization is provided in the `optim_isotropic.py` script, which can be run similarly.

The dependencies for this code are listed in the `pyproject.toml` file. You can install them using. UV or similar virtual environment manager is recommended.

The optimization will be performed using the provided data, which is digitized & smoothed version of Fig 9a from Sadeghinia, M.J., Skallerud, B., Holzapfel, G.A., Prot, V., 2022. Biomechanics of mitral valve leaflets: Second harmonic generation microscopy, biaxial mechanical tests and tissue modeling. Acta Biomaterialia 141, 244–254. https://doi.org/10.1016/j.actbio.2022.01.003. Correspondingly, the FEA side runs equi-biaxial tests implemented in the `feb` file in the directory. If you use this code in your project, please make sure to update the optimization routine and the FEA side to match the data/experiment you are using for optimization.

## Mitral valve case study
Run the FEB files in terminal or in GUI. Ensure the plugin is loaded properly. See the readme file inside the directory.
