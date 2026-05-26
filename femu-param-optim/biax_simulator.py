import os
import pandas as pd

import numpy as np
from febioToolkit import FEBwriter, logFileParser


def writeFeb(mp: dict[str, float], ref_fname: str, outf_tag: str = "sim") -> str:
    fw = FEBwriter(ref_fname)
    fw.readMesh(surf_type="quad4")
    fw.addMaterial(
        mat_id="1",
        mat_name="Material1",
        mat_type="Octahedral Fibrous Material Model",
        params=mp,
        density=1e-3,
        mat_axes_type="angles",
        mat_axes_data={"theta": 0, "phi": 90},
    )
    target_fname = "sim" + "_" + outf_tag  # + "_" + name_suffix
    fw.addLogVariable(loc="node_data", var_list=[
                      "x", "y", "z"], outfile=f"{target_fname}_node_data.csv")
    fw.addLogVariable(
        loc="element_data", var_list=["sx", "sy", "sz", "Fxx", "Fyy", "Fzz"], outfile=f"{target_fname}_elem_data.csv"
    )
    target_fname += ".feb"
    fw.save_as(target_fname)
    return target_fname


def dataParse(base_fname: str):
    base_fname = base_fname.replace(".feb", "")
    mesh = FEBwriter(f"./{base_fname}.feb")
    mesh.readMesh(surf_type="quad4")

    # node_data, node_data_map = logFileParser(f"{base_fname}_node_data.csv", columns=3)
    elem_data, timePts, elem_data_map = logFileParser(f"{base_fname}_elem_data.csv", columns=6)

    # compute uniaxial stress-strain curve based on element data
    sxx = elem_data[:, :, elem_data_map["sx"]].mean(axis=1)  # cauchy stress - 11
    syy = elem_data[:, :, elem_data_map["sy"]].mean(axis=1)  # cauchy stress - 22
    szz = elem_data[:, :, elem_data_map["sz"]].mean(axis=1)  # cauchy stress - 33
    Fxx = elem_data[:, :, elem_data_map["Fxx"]].mean(axis=1)  # Deformation gradient - 11
    Fyy = elem_data[:, :, elem_data_map["Fyy"]].mean(axis=1)  # Deformation gradient - 22
    Fzz = elem_data[:, :, elem_data_map["Fzz"]].mean(axis=1)  # Deformation gradient - 33

    # assert that Exx and Sxx variances are not that bad across elements
    sxx_var = elem_data[-1, :, elem_data_map["sx"]].var()
    syy_var = elem_data[-1, :, elem_data_map["sy"]].var()
    szz_var = elem_data[-1, :, elem_data_map["sz"]].var()
    Fxx_var = elem_data[-1, :, elem_data_map["Fxx"]].var()
    Fyy_var = elem_data[-1, :, elem_data_map["Fyy"]].var()
    Fzz_var = elem_data[-1, :, elem_data_map["Fzz"]].var()

    if any([sxx_var, syy_var, szz_var, Fxx_var, Fyy_var, Fzz_var]) > 1e-3:
        print("================== Warning: Variance across elements is high. ==================")

    df = pd.DataFrame(np.c_[sxx, syy, szz, Fxx, Fyy, Fzz], columns=[
                      "sxx", "syy", "szz", "Fxx", "Fyy", "Fzz"])
    df.to_csv(f"{base_fname}_dataset.csv", index=False)

    return df


def runSimulation(feb_fname: str, auto_skip: bool = False) -> pd.DataFrame | None:
    os.system("rm -f *.csv")
    os.system("rm -f *.xplt")
    xplt_fname = feb_fname.replace(".feb", ".xplt")

    if auto_skip and os.path.exists(xplt_fname):
        print(f"Skipping simulation for {feb_fname} since .xplt file already exists")
    else:
        print(f"------------ Running simulation for {feb_fname} -------------")
        os.system(
            f"febio4 {feb_fname} -import ../oct-fib-mat-model/build/lib/libOctFibMatModel.dylib -silent")

    try:
        results = dataParse(base_fname=feb_fname)
        return results
    except:
        print("Failed to parse the data file")
        return None


def runBiaxialSimulation(
    params: dict[str, float],
    auto_skip: bool = False,
    ref_fname: str = "./biax_sample_dc.feb",
    outf_tag: str = "equibiax_dctrl_tension",
) -> pd.DataFrame | None:
    fname = writeFeb(params, ref_fname=ref_fname, outf_tag=outf_tag)  # write FEB and get the data
    data_b = runSimulation(fname, auto_skip=auto_skip)  # biaxial data
    return data_b
