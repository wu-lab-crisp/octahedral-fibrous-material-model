import os
import subprocess

import pandas as pd

import numpy as np
from febioToolkit import FEBwriter, logFileParser
# from matplotlib import pyplot as plt


def updateFEB(mp: dict[str, float], ref_fname: str, outf_tag: str = "trial", phi_f: float = 0.1) -> str:
    fw = FEBwriter(ref_fname)
    fw.readMesh(surf_type="quad4")
    mp["phi_f"] = phi_f  # <<<---- force add, outside the optimization pathway
    mp["lam0_axial"] = 1.0
    mp["lam0_diag"] = 1.0
    # update the material parameters in the FEB file
    fw.addMaterial(mat_id="1",
                   mat_name="Material1",
                   mat_type="OctahedralOrthotropicPreStretch",
                   params=mp,
                   density=1e-6,
                   mat_axes_type="angles",
                   mat_axes_data={"theta": 0, "phi": 90})

    target_fname = ref_fname.replace(".feb", f"_{outf_tag}")
    fw.addLogVariable(loc="node_data", var_list=["x", "y", "z"],
                      outfile=f"{target_fname}_node_data.csv")
    fw.addLogVariable(loc="element_data",
                      var_list=["Fxx", "Fyy", "Fzz", "Pxx", "Pyy", "Pzz"],
                      outfile=f"{target_fname}_elem_data.csv")
    fw.save_as(target_fname + ".feb")
    return target_fname


def simulate(fname: str, auto_skip: bool = False) -> pd.DataFrame:
    # subprocess.run("rm -f *.csv", shell=True)
    # subprocess.run("rm -f *.xplt", shell=True)

    if auto_skip and os.path.exists(fname + "_elem_data.csv"):
        print(f"Skipping simulation for {fname} since .xplt file already exists")
    else:
        print(f"------------ Running simulation for {fname} -------------")
        # subprocess.run(f"febio4 {fname} -silent", shell=True)
        subprocess.run(f"febio4 {fname} -silent", check=True, shell=True)
    try:
        darr, _, labels = logFileParser(fname + "_elem_data.csv")
        pxx = darr[:, :, labels["Pxx"]]
        pyy = darr[:, :, labels["Pyy"]]
        fxx = darr[:, :, labels["Fxx"]]
        fyy = darr[:, :, labels["Fyy"]]
        fzz = darr[:, :, labels["Fzz"]]
        df = pd.DataFrame({"Pxx": pxx.flatten(), "Pyy": pyy.flatten(),
                           "Fxx": fxx.flatten(), "Fyy": fyy.flatten(), "Fzz": fzz.flatten()})
        return df
    except:
        raise RuntimeError(f"Simulation failed for {fname}, cannot compute objective function")
