import json
import logging
import subprocess

import jax
import matplotlib.pyplot as plt
import json
# from biax_simulator import runBiaxialSimulation
import numpy as np
import pandas as pd
import optax
from biaxSimulator import simulate, updateFEB
from jax import config, numpy as jnp
from scipy.interpolate import Akima1DInterpolator as interp
from jaxPK1 import computePK1_batch
# Disable LaTeX rendering; use Arial for text and DejaVu Sans for math
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.fontset'] = 'dejavusans'
config.update("jax_enable_x64", True)
config.update("jax_debug_nans", True)


# %% Load and pre-process the experimental data
# logger setup
logging.basicConfig(filename="calibration_log.log",
                    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
exp_biax_circ = np.loadtxt("./data/data_disp_ctrl/biax_circ.csv", delimiter=",")
exp_biax_rad = np.loadtxt("./data/data_disp_ctrl/biax_rad.csv", delimiter=",")
exp_sh_x_circ = np.loadtxt("./data/data_disp_ctrl/shear_x_circ.csv", delimiter=",")
exp_sh_x_rad = np.loadtxt("./data/data_disp_ctrl/shear_x_rad.csv", delimiter=",")
exp_sh_y_circ = np.loadtxt("./data/data_disp_ctrl/shear_y_circ.csv", delimiter=",")
exp_sh_y_rad = np.loadtxt("./data/data_disp_ctrl/shear_y_rad.csv", delimiter=",")
exp_uax_cx_circ = np.loadtxt("./data/data_disp_ctrl/uax_cx_circ.csv", delimiter=",")
exp_uax_cx_rad = np.loadtxt("./data/data_disp_ctrl/uax_cx_rad.csv", delimiter=",")
exp_uax_cy_circ = np.loadtxt("./data/data_disp_ctrl/uax_cy_circ.csv", delimiter=",")
exp_uax_cy_rad = np.loadtxt("./data/data_disp_ctrl/uax_cy_rad.csv", delimiter=",")

# find min and max stretch values for each of these datasets

exp_ranges = {
    "exp_biax_circ": (float(np.min(exp_biax_circ[:, 0])), float(np.max(exp_biax_circ[:, 0]))),
    "exp_biax_rad": (float(np.min(exp_biax_rad[:, 0])), float(np.max(exp_biax_rad[:, 0]))),
    "exp_sh_x_circ": (float(np.min(exp_sh_x_circ[:, 0])), float(np.max(exp_sh_x_circ[:, 0]))),
    "exp_sh_x_rad": (float(np.min(exp_sh_x_rad[:, 0])), float(np.max(exp_sh_x_rad[:, 0]))),
    "exp_sh_y_circ": (float(np.min(exp_sh_y_circ[:, 0])), float(np.max(exp_sh_y_circ[:, 0]))),
    "exp_sh_y_rad": (float(np.min(exp_sh_y_rad[:, 0])), float(np.max(exp_sh_y_rad[:, 0]))),
    "exp_uax_cx_circ": (float(np.min(exp_uax_cx_circ[:, 0])), float(np.max(exp_uax_cx_circ[:, 0]))),
    "exp_uax_cx_rad": (float(np.min(exp_uax_cx_rad[:, 0])), float(np.max(exp_uax_cx_rad[:, 0]))),
    "exp_uax_cy_circ": (float(np.min(exp_uax_cy_circ[:, 0])), float(np.max(exp_uax_cy_circ[:, 0]))),
    "exp_uax_cy_rad": (float(np.min(exp_uax_cy_rad[:, 0])), float(np.max(exp_uax_cy_rad[:, 0]))),
}


def sort_and_dedup(arr: np.ndarray) -> np.ndarray:
    """Sort by first column and remove duplicate x-values (keeping the last occurrence)."""
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    # keep only rows where x strictly increases from the previous kept row
    keep = np.ones(len(arr), dtype=bool)
    keep[1:] = np.diff(arr[:, 0]) > 0
    return arr[keep]


# sort the dataset by first column and remove duplicate x-values (keeping the last occurrence)
exp_biax_circ = sort_and_dedup(exp_biax_circ)
exp_biax_rad = sort_and_dedup(exp_biax_rad)
exp_sh_x_circ = sort_and_dedup(exp_sh_x_circ)
exp_sh_x_rad = sort_and_dedup(exp_sh_x_rad)
exp_sh_y_circ = sort_and_dedup(exp_sh_y_circ)
exp_sh_y_rad = sort_and_dedup(exp_sh_y_rad)
exp_uax_cx_circ = sort_and_dedup(exp_uax_cx_circ)
exp_uax_cx_rad = sort_and_dedup(exp_uax_cx_rad)
exp_uax_cy_circ = sort_and_dedup(exp_uax_cy_circ)
exp_uax_cy_rad = sort_and_dedup(exp_uax_cy_rad)

# # create interpolation functions --- stretch IN, stress OUT
exp_biax_circ_i = interp(exp_biax_circ[:, 0], exp_biax_circ[:, 1], extrapolate=True)
exp_biax_rad_i = interp(exp_biax_rad[:, 0], exp_biax_rad[:, 1], extrapolate=True)
exp_sh_x_circ_i = interp(exp_sh_x_circ[:, 0], exp_sh_x_circ[:, 1], extrapolate=True)
exp_sh_x_rad_i = interp(exp_sh_x_rad[:, 0], exp_sh_x_rad[:, 1], extrapolate=True)
exp_sh_y_circ_i = interp(exp_sh_y_circ[:, 0], exp_sh_y_circ[:, 1], extrapolate=True)
exp_sh_y_rad_i = interp(exp_sh_y_rad[:, 0], exp_sh_y_rad[:, 1], extrapolate=True)
exp_uax_cx_circ_i = interp(exp_uax_cx_circ[:, 0], exp_uax_cx_circ[:, 1], extrapolate=True)
exp_uax_cx_rad_i = interp(exp_uax_cx_rad[:, 0], exp_uax_cx_rad[:, 1], extrapolate=True)
exp_uax_cy_circ_i = interp(exp_uax_cy_circ[:, 0], exp_uax_cy_circ[:, 1], extrapolate=True)
exp_uax_cy_rad_i = interp(exp_uax_cy_rad[:, 0], exp_uax_cy_rad[:, 1], extrapolate=True)


def trimF(F_arr: jnp.ndarray, circ_range: tuple[float, float], rad_range: tuple[float, float]) -> jnp.ndarray:
    """Trim the F array to only include rows where the circumferential and radial stretches are within the specified ranges."""
    circ_stretch = F_arr[:, 0, 0]
    rad_stretch = F_arr[:, 1, 1]
    mask = (circ_stretch >= circ_range[0]) & (circ_stretch <= circ_range[1]) & \
        (rad_stretch >= rad_range[0]) & (rad_stretch <= rad_range[1])
    # print(mask)
    return F_arr[mask]

# # compare actual and interpolated data in plot


fig, ax = plt.subplots(2, 3, figsize=(18, 10))
ax[0, 0].plot(exp_biax_circ[:, 0], exp_biax_circ[:, 1], "b-", label="Circ -- EXP", lw=2)
ax[0, 0].plot(exp_biax_rad[:, 0], exp_biax_rad[:, 1], "r-", label="Rad -- EXP", lw=2)
ax[0, 0].plot(exp_biax_circ[:, 0], exp_biax_circ_i(
    exp_biax_circ[:, 0]), "g--", label="Circ -- Interp", lw=1)
ax[0, 0].plot(exp_biax_rad[:, 0], exp_biax_rad_i(
    exp_biax_rad[:, 0]), "m--", label="Rad -- Interp", lw=1)
ax[0, 0].legend()

ax[0, 1].plot(exp_sh_x_circ[:, 0], exp_sh_x_circ[:, 1], "b-", label="Circ -- EXP", lw=2)
ax[0, 1].plot(exp_sh_x_rad[:, 0], exp_sh_x_rad[:, 1], "r-", label="Rad -- EXP", lw=2)
ax[0, 1].plot(exp_sh_x_circ[:, 0], exp_sh_x_circ_i(
    exp_sh_x_circ[:, 0]), "g--", label="Circ -- Interp", lw=1)
ax[0, 1].plot(exp_sh_x_rad[:, 0], exp_sh_x_rad_i(
    exp_sh_x_rad[:, 0]), "m--", label="Rad -- Interp", lw=1)
ax[0, 1].legend()

ax[0, 2].plot(exp_sh_y_circ[:, 0], exp_sh_y_circ[:, 1], "b-", label="Circ -- EXP", lw=2)
ax[0, 2].plot(exp_sh_y_rad[:, 0], exp_sh_y_rad[:, 1], "r-", label="Rad -- EXP", lw=2)
ax[0, 2].plot(exp_sh_y_circ[:, 0], exp_sh_y_circ_i(
    exp_sh_y_circ[:, 0]), "g--", label="Circ -- Interp", lw=1)
ax[0, 2].plot(exp_sh_y_rad[:, 0], exp_sh_y_rad_i(
    exp_sh_y_rad[:, 0]), "m--", label="Rad -- Interp", lw=1)
ax[0, 2].legend()


ax[1, 0].plot(exp_uax_cx_circ[:, 0], exp_uax_cx_circ[:, 1], "b-", label="Circ -- EXP", lw=2)
ax[1, 0].plot(exp_uax_cx_rad[:, 0], exp_uax_cx_rad[:, 1], "r-", label="Rad -- EXP", lw=2)
ax[1, 0].plot(exp_uax_cx_circ[:, 0], exp_uax_cx_circ_i(
    exp_uax_cx_circ[:, 0]), "g--", label="Circ -- Interp", lw=1)
ax[1, 0].plot(exp_uax_cx_rad[:, 0], exp_uax_cx_rad_i(
    exp_uax_cx_rad[:, 0]), "m--", label="Rad -- Interp", lw=1)
ax[1, 0].legend()

ax[1, 1].plot(exp_uax_cy_circ[:, 0], exp_uax_cy_circ[:, 1], "b-", label="Circ -- EXP", lw=2)
ax[1, 1].plot(exp_uax_cy_rad[:, 0], exp_uax_cy_rad[:, 1], "r-", label="Rad -- EXP", lw=2)
ax[1, 1].plot(exp_uax_cy_circ[:, 0], exp_uax_cy_circ_i(
    exp_uax_cy_circ[:, 0]), "g--", label="Circ -- Interp", lw=1)
ax[1, 1].plot(exp_uax_cy_rad[:, 0], exp_uax_cy_rad_i(
    exp_uax_cy_rad[:, 0]), "m--", label="Rad -- Interp", lw=1)
ax[1, 1].legend()

plt.savefig("experimental_data_with_interp.png", dpi=200)
# %% Define optization problem and associated functions
best_loss = 1e9
best_params = list()


# %% Define optimization step and loop
# set up optimizer


# optim = optax.adam(learning_rate=lr)
param_ids = ["theta", "delta", "Ea", "Ed", "ma", "md", "En", "nu"]
# Starting vector selected from a multistart search for the manuscript fit.
params = jnp.array([1.37, 0.30, 20.5, 26.0, 8.3, 12.8, 18.0, 0.37])
param_mins = jnp.array([jnp.pi / 32, jnp.pi / 32, 0.01, 0.01, 2, 2, 0.01, 0.01])
param_maxs = jnp.array([jnp.pi / 2 - 1e-3, jnp.pi / 2 - 1e-3,
                        1E5, 1E5, 15, 15, 1E5, 0.47])


def stressLoss(F: jnp.ndarray, params: jnp.ndarray, px: jnp.ndarray,
               py: jnp.ndarray) -> jnp.ndarray:
    stress_pk1 = computePK1_batch(F, *params)
    px_pred = stress_pk1[:, 0, 0]
    py_pred = stress_pk1[:, 1, 1]
    px_scale = jnp.mean(px**2)
    py_scale = jnp.mean(py**2)
    in_plane_loss = (jnp.mean((px - px_pred)**2) / px_scale
                     + jnp.mean((py - py_pred)**2) / py_scale)
    # The out-of-plane surface is traction free, so the target P33 is zero.
    p33_scale = 0.5 * (px_scale + py_scale)
    p33_loss = jnp.mean(stress_pk1[:, 2, 2]**2) / p33_scale
    return in_plane_loss + p33_loss


def paramLoss(params: jnp.ndarray) -> jnp.ndarray:
    delta_min_side = jnp.maximum(param_mins - params, 0)
    delta_max_side = jnp.maximum(params - param_maxs, 0)
    return jnp.sum(delta_min_side**2) + jnp.sum(delta_max_side**2)


# plotter
def generateF(df: pd.DataFrame) -> jnp.ndarray:
    fxx = df["Fxx"].to_numpy()
    fyy = df["Fyy"].to_numpy()
    fzz = df["Fzz"].to_numpy()
    F_arr = jnp.array([jnp.diag(d) for d in np.c_[fxx, fyy, fzz]])
    return F_arr


def generateParr(df: pd.DataFrame) -> jnp.ndarray:
    pxx = df["Pxx"].to_numpy()
    pyy = df["Pyy"].to_numpy()
    pzz = df["Pzz"].to_numpy()
    P_arr = jnp.array([jnp.diag(d) for d in np.c_[pxx, pyy, pzz]])
    return P_arr


def cleanup():
    print("Cleaning up the trial files...")
    subprocess.run("rm -f *_trial.feb", shell=True)
    subprocess.run("rm -f *_trial.xplt", shell=True)
    subprocess.run("rm -f *_trial.log", shell=True)
    subprocess.run("rm -f *_trial_*.csv", shell=True)


def plotter(params: jnp.ndarray, file_tag: str, incl_jax: bool = False):
    params_l = jnp.clip(params, param_mins, param_maxs)  # clip the parameters to be within bounds
    p_dict = {p: float(v) for (p, v) in zip(param_ids, params_l)}
    # compute alpha_1 and alpha_2 from theta and delta, then remove theta and delta from the dictionary
    p_dict["alpha_1"] = np.sin(p_dict["theta"]) * np.cos(p_dict["delta"])
    p_dict["alpha_2"] = np.sin(p_dict["theta"]) * np.sin(p_dict["delta"])
    p_dict.__delitem__("theta")
    p_dict.__delitem__("delta")

    # biax test
    fname_biax = updateFEB(p_dict, "biaxBaseDC_biax.feb")
    fname_shear_x = updateFEB(p_dict, "biaxBaseDC_shear_x.feb")
    fname_shear_y = updateFEB(p_dict, "biaxBaseDC_shear_y.feb")
    fname_uax_cx = updateFEB(p_dict, "biaxBaseDC_uax_cx.feb")
    fname_uax_cy = updateFEB(p_dict, "biaxBaseDC_uax_cy.feb")

    dset_biax = simulate(fname_biax, auto_skip=False)
    dset_sh_x = simulate(fname_shear_x, auto_skip=False)
    dset_sh_y = simulate(fname_shear_y, auto_skip=False)
    dset_uax_cx = simulate(fname_uax_cx, auto_skip=False)
    dset_uax_cy = simulate(fname_uax_cy, auto_skip=False)

    Farr_biax = generateF(dset_biax)
    Farr_sh_x = generateF(dset_sh_x)
    Farr_sh_y = generateF(dset_sh_y)
    Farr_uax_cx = generateF(dset_uax_cx)
    Farr_uax_cy = generateF(dset_uax_cy)

    # get synthetic stress data for the biaxial test from the JAX implementation
    pk1_biax_jax = computePK1_batch(Farr_biax, *params_l)
    pk1_sh_x_jax = computePK1_batch(Farr_sh_x, *params_l)
    pk1_sh_y_jax = computePK1_batch(Farr_sh_y, *params_l)
    pk1_uax_cx_jax = computePK1_batch(Farr_uax_cx, *params_l)
    pk1_uax_cy_jax = computePK1_batch(Farr_uax_cy, *params_l)

    # plot the results
    _, ax = plt.subplots(2, 3, figsize=(18, 10))
    # ax[0, 0] -> biax results
    ax[0, 0].plot(Farr_biax[:, 0, 0], dset_biax["Pxx"], "r-", label="Circ -- SIM", lw=2)
    ax[0, 0].plot(Farr_biax[:, 1, 1], dset_biax["Pyy"], "r--", label="Rad -- SIM", lw=2)
    if incl_jax:
        ax[0, 0].plot(Farr_biax[:, 0, 0], pk1_biax_jax[:, 0, 0], "g-", label="Circ -- JAX", lw=1)
        ax[0, 0].plot(Farr_biax[:, 1, 1], pk1_biax_jax[:, 1, 1], "g--", label="Rad -- JAX", lw=1)
    ax[0, 0].plot(exp_biax_circ[:, 0], exp_biax_circ[:, 1], "k-", label="Circ -- EXP")
    ax[0, 0].plot(exp_biax_rad[:, 0], exp_biax_rad[:, 1], "k--", label="Rad -- EXP")
    ax[0, 0].set_title("Biaxial Test Results")
    ax[0, 0].set_xlabel("Stretch")
    ax[0, 0].set_ylabel("Stress")
    ax[0, 0].legend()

    # ax[0, 1] -> shear x results
    ax[0, 1].plot(Farr_sh_x[:, 0, 0], dset_sh_x["Pxx"], "r-", label="Circ -- SIM", lw=2)
    ax[0, 1].plot(Farr_sh_x[:, 1, 1], dset_sh_x["Pyy"], "r--", label="Rad -- SIM", lw=2)
    if incl_jax:
        ax[0, 1].plot(Farr_sh_x[:, 0, 0], pk1_sh_x_jax[:, 0, 0], "g-", label="Circ -- JAX", lw=1)
        ax[0, 1].plot(Farr_sh_x[:, 1, 1], pk1_sh_x_jax[:, 1, 1], "g--", label="Rad -- JAX", lw=1)
    ax[0, 1].plot(exp_sh_x_circ[:, 0], exp_sh_x_circ[:, 1], "k-", label="Circ -- EXP")
    ax[0, 1].plot(exp_sh_x_rad[:, 0], exp_sh_x_rad[:, 1], "k--", label="Rad -- EXP")
    ax[0, 1].set_title("Shear X Test Results")
    ax[0, 1].set_xlabel("Stretch")
    ax[0, 1].set_ylabel("Stress")
    ax[0, 1].legend()

    # ax[0, 2] -> shear y results
    ax[0, 2].plot(Farr_sh_y[:, 0, 0], dset_sh_y["Pxx"], "r-", label="Circ -- SIM", lw=2)
    ax[0, 2].plot(Farr_sh_y[:, 1, 1], dset_sh_y["Pyy"], "r--", label="Rad -- SIM", lw=2)
    if incl_jax:
        ax[0, 2].plot(Farr_sh_y[:, 0, 0], pk1_sh_y_jax[:, 0, 0], "g-", label="Circ -- JAX", lw=1)
        ax[0, 2].plot(Farr_sh_y[:, 1, 1], pk1_sh_y_jax[:, 1, 1], "g--", label="Rad -- JAX", lw=1)
    ax[0, 2].plot(exp_sh_y_circ[:, 0], exp_sh_y_circ[:, 1], "k-", label="Circ -- EXP")
    ax[0, 2].plot(exp_sh_y_rad[:, 0], exp_sh_y_rad[:, 1], "k--", label="Rad -- EXP")
    ax[0, 2].set_title("Shear Y Test Results")
    ax[0, 2].set_xlabel("Stretch")
    ax[0, 2].set_ylabel("Stress")
    ax[0, 2].legend()

    # ax[1, 0] -> uax_cx results
    ax[1, 0].plot(Farr_uax_cx[:, 0, 0], dset_uax_cx["Pxx"], "r-", label="Circ -- SIM", lw=2)
    ax[1, 0].plot(Farr_uax_cx[:, 1, 1], dset_uax_cx["Pyy"], "r--", label="Rad -- SIM", lw=2)
    if incl_jax:
        ax[1, 0].plot(Farr_uax_cx[:, 0, 0], pk1_uax_cx_jax[:, 0, 0],
                      "g-", label="Circ -- JAX", lw=1)
        ax[1, 0].plot(Farr_uax_cx[:, 1, 1], pk1_uax_cx_jax[:, 1, 1],
                      "g--", label="Rad -- JAX", lw=1)
    ax[1, 0].plot(exp_uax_cx_circ[:, 0], exp_uax_cx_circ[:, 1],
                  "k-", label="Circ -- EXP")
    ax[1, 0].plot(exp_uax_cx_rad[:, 0], exp_uax_cx_rad[:, 1], "k--", label="Rad -- EXP")
    ax[1, 0].set_title("UAX CX Test Results")
    ax[1, 0].set_xlabel("Stretch")
    ax[1, 0].set_ylabel("Stress")
    ax[1, 0].legend()

    # ax[1, 1] -> uax_cy results
    ax[1, 1].plot(Farr_uax_cy[:, 0, 0], dset_uax_cy["Pxx"], "r-", label="Circ -- SIM", lw=2)
    ax[1, 1].plot(Farr_uax_cy[:, 1, 1], dset_uax_cy["Pyy"], "r--", label="Rad -- SIM", lw=2)
    if incl_jax:
        ax[1, 1].plot(Farr_uax_cy[:, 0, 0], pk1_uax_cy_jax[:, 0, 0],
                      "g-", label="Circ -- JAX", lw=1)
        ax[1, 1].plot(Farr_uax_cy[:, 1, 1], pk1_uax_cy_jax[:, 1, 1],
                      "g--", label="Rad -- JAX", lw=1)
    ax[1, 1].plot(exp_uax_cy_circ[:, 0], exp_uax_cy_circ[:, 1], "k-", label="Circ -- EXP")
    ax[1, 1].plot(exp_uax_cy_rad[:, 0], exp_uax_cy_rad[:, 1], "k--", label="Rad -- EXP")
    ax[1, 1].set_title("UAX CY Test Results")
    ax[1, 1].set_xlabel("Stretch")
    ax[1, 1].set_ylabel("Stress")
    ax[1, 1].legend()

    # ax[1, 2] -> compare stretch values between experimental and simulation
    t_new = np.linspace(0, 1, 100)
    t = np.linspace(0, 1, len(exp_biax_circ[:, 0]))
    biax_circ_ival = np.interp(t_new, t, exp_biax_circ[:, 0])
    t = np.linspace(0, 1, len(exp_biax_rad[:, 0]))
    biax_rad_ival = np.interp(t_new, t, exp_biax_rad[:, 0])
    ax[1, 2].plot(biax_circ_ival, biax_rad_ival, "b-", label="BIAX_C_EXP", lw=4)
    ax[1, 2].plot(Farr_biax[:, 0, 0], Farr_biax[:, 1, 1],
                  "rx", label="BIAX_C_SIM", markersize=1, lw=1)

    t = np.linspace(0, 1, len(exp_sh_x_circ[:, 0]))
    shx_circ_ival = np.interp(t_new, t, exp_sh_x_circ[:, 0])
    t = np.linspace(0, 1, len(exp_sh_x_rad[:, 0]))
    shx_rad_ival = np.interp(t_new, t, exp_sh_x_rad[:, 0])
    ax[1, 2].plot(shx_circ_ival, shx_rad_ival[::-1], "b-", label="SH_EXP", lw=4)
    ax[1, 2].plot(Farr_sh_x[:, 0, 0], Farr_sh_x[:, 1, 1], "rx", label="SH_SIM", markersize=1, lw=1)

    t = np.linspace(0, 1, len(exp_sh_y_circ[:, 0]))
    shy_circ_ival = np.interp(t_new, t, exp_sh_y_circ[:, 0])
    t = np.linspace(0, 1, len(exp_sh_y_rad[:, 0]))
    shy_rad_ival = np.interp(t_new, t, exp_sh_y_rad[:, 0])
    ax[1, 2].plot(shy_circ_ival[::-1], shy_rad_ival, "b-", label="SH_Y_EXP", lw=4)
    ax[1, 2].plot(Farr_sh_y[:, 0, 0], Farr_sh_y[:, 1, 1], "rx", label="SH_Y_SIM",
                  markersize=1, lw=1)

    t = np.linspace(0, 1, len(exp_uax_cx_circ[:, 0]))
    uax_cx_circ_ival = np.interp(t_new, t, exp_uax_cx_circ[:, 0])
    t = np.linspace(0, 1, len(exp_uax_cx_rad[:, 0]))
    uax_cx_rad_ival = np.interp(t_new, t, exp_uax_cx_rad[:, 0])
    ax[1, 2].plot(uax_cx_circ_ival, uax_cx_rad_ival, "b-", label="UAX_CX_EXP", lw=4)
    ax[1, 2].plot(Farr_uax_cx[:, 0, 0], Farr_uax_cx[:, 1, 1],
                  "rx", label="UAX_CX_SIM", markersize=1, lw=1)

    t = np.linspace(0, 1, len(exp_uax_cy_circ[:, 0]))
    uax_cy_circ_ival = np.interp(t_new, t, exp_uax_cy_circ[:, 0])
    t = np.linspace(0, 1, len(exp_uax_cy_rad[:, 0]))
    uax_cy_rad_ival = np.interp(t_new, t, exp_uax_cy_rad[:, 0])
    ax[1, 2].plot(uax_cy_circ_ival, uax_cy_rad_ival, "b-", label="UAX_CY_EXP", lw=4)
    ax[1, 2].plot(Farr_uax_cy[:, 0, 0], Farr_uax_cy[:, 1, 1],
                  "rx", label="UAX_CY_SIM", markersize=1, lw=1)

    ax[1, 2].set_title("Stretch Comparison")
    ax[1, 2].set_xlabel("Circ Stretch")
    ax[1, 2].set_ylabel("Rad Stretch")
    ax[1, 2].legend()
    plt.tight_layout()

    cleanup()
    plt.savefig(f"plot_{file_tag}.png", dpi=200)


# plotter(jnp.array([0.5, 0.5, 100, 100, 3, 3, 10, 0.3]), file_tag="initial")
F_arrs = {"biax": jnp.eye(3), "shear_x": jnp.eye(3), "shear_y": jnp.eye(3),
          "uax_cx": jnp.eye(3), "uax_cy": jnp.eye(3)}

P_arrs_interp = {"biax": jnp.eye(3), "shear_x": jnp.eye(3), "shear_y": jnp.eye(3),
                 "uax_cx": jnp.eye(3), "uax_cy": jnp.eye(3)}  # <--- do I even need this? :/

loss_value = 1e9
N_iters = 50000
# dummy F array for the first iteration since we don't have a simulation output yet
F_arr = jnp.ones((10, 3, 3))
f_update_freq = 100
n_stop = 1000
plt_freq = 500
lr = optax.exponential_decay(init_value=0.01, transition_steps=f_update_freq * 6,
                             decay_rate=0.99, end_value=0.005, staircase=True)
optim = optax.chain(
    # prevent any single huge gradient spike from blowing up all params
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=lr),
)
opt_state = optim.init(params)

def material_parameters(params):
    clipped = jnp.clip(params, param_mins, param_maxs)
    parameters = {name: float(value) for name, value in zip(param_ids, clipped)}
    theta = parameters.pop("theta")
    delta = parameters.pop("delta")
    parameters["alpha_1"] = np.sin(theta) * np.cos(delta)
    parameters["alpha_2"] = np.sin(theta) * np.sin(delta)
    return parameters


def refresh_febio(p_dict, F_arrs, P_arrs_interp):
    df_biax = simulate(updateFEB(p_dict, "biaxBaseDC_biax.feb"), auto_skip=False)
    F_arrs["biax"] = trimF(generateF(df_biax), exp_ranges["exp_biax_circ"],
                           exp_ranges["exp_biax_rad"])
    P_arrs_interp["biax"] = np.c_[exp_biax_circ_i(F_arrs["biax"][:, 0, 0]),
                                  exp_biax_rad_i(F_arrs["biax"][:, 1, 1])]

    df_shear_x = simulate(updateFEB(p_dict, "biaxBaseDC_shear_x.feb"), auto_skip=False)
    F_arrs["shear_x"] = trimF(generateF(df_shear_x),
                              exp_ranges["exp_sh_x_circ"], exp_ranges["exp_sh_x_rad"])
    P_arrs_interp["shear_x"] = np.c_[exp_sh_x_circ_i(F_arrs["shear_x"][:, 0, 0]),
                                     exp_sh_x_rad_i(F_arrs["shear_x"][:, 1, 1])]

    df_shear_y = simulate(updateFEB(p_dict, "biaxBaseDC_shear_y.feb"), auto_skip=False)
    F_arrs["shear_y"] = trimF(generateF(df_shear_y),
                              exp_ranges["exp_sh_y_circ"], exp_ranges["exp_sh_y_rad"])
    P_arrs_interp["shear_y"] = np.c_[exp_sh_y_circ_i(F_arrs["shear_y"][:, 0, 0]),
                                     exp_sh_y_rad_i(F_arrs["shear_y"][:, 1, 1])]

    df_uax_cx = simulate(updateFEB(p_dict, "biaxBaseDC_uax_cx.feb"), auto_skip=False)
    F_arrs["uax_cx"] = trimF(generateF(df_uax_cx),
                             exp_ranges["exp_uax_cx_circ"], exp_ranges["exp_uax_cx_rad"])
    P_arrs_interp["uax_cx"] = np.c_[exp_uax_cx_circ_i(F_arrs["uax_cx"][:, 0, 0]),
                                    exp_uax_cx_rad_i(F_arrs["uax_cx"][:, 1, 1])]

    df_uax_cy = simulate(updateFEB(p_dict, "biaxBaseDC_uax_cy.feb"), auto_skip=False)
    F_arrs["uax_cy"] = trimF(generateF(df_uax_cy),
                             exp_ranges["exp_uax_cy_circ"], exp_ranges["exp_uax_cy_rad"])
    P_arrs_interp["uax_cy"] = np.c_[exp_uax_cy_circ_i(F_arrs["uax_cy"][:, 0, 0]),
                                    exp_uax_cy_rad_i(F_arrs["uax_cy"][:, 1, 1])]


def computeOverallLoss(params, F_arrs, P_arrs_interp):
    params_clipped = jnp.clip(params, param_mins, param_maxs)
    stress_loss_biax = stressLoss(F_arrs["biax"], params_clipped,
                                  P_arrs_interp["biax"][:, 0],
                                  P_arrs_interp["biax"][:, 1])
    stress_loss_shear_x = stressLoss(F_arrs["shear_x"], params_clipped,
                                     P_arrs_interp["shear_x"][:, 0],
                                     P_arrs_interp["shear_x"][:, 1])
    stress_loss_shear_y = stressLoss(F_arrs["shear_y"], params_clipped,
                                     P_arrs_interp["shear_y"][:, 0],
                                     P_arrs_interp["shear_y"][:, 1])
    stress_loss_uax_cx = stressLoss(F_arrs["uax_cx"], params_clipped,
                                    P_arrs_interp["uax_cx"][:, 0],
                                    P_arrs_interp["uax_cx"][:, 1])
    stress_loss_uax_cy = stressLoss(F_arrs["uax_cy"], params_clipped,
                                    P_arrs_interp["uax_cy"][:, 0],
                                    P_arrs_interp["uax_cy"][:, 1])
    param_loss = paramLoss(params)
    loss_total = (stress_loss_biax + stress_loss_shear_x + stress_loss_shear_y +
                  stress_loss_uax_cx + stress_loss_uax_cy + param_loss)
    return loss_total


loss_and_grad = jax.jit(jax.value_and_grad(computeOverallLoss))

last_loss = loss_value
for i in range(N_iters):
    if i % f_update_freq == 0:  # update F arrays
        print("---> Updating F_arr with mat parameters: ", params)
        p_dict = material_parameters(params)
        print("---> Updated FEB parameters: ", p_dict)
        with open("optimized_params.json", "w") as f:
            json.dump(p_dict, f, indent=4)

        refresh_febio(p_dict, F_arrs, P_arrs_interp)

    total_loss, grads = loss_and_grad(params, F_arrs, P_arrs_interp)

    if jnp.abs(last_loss - total_loss) < 1e-4:
        n_stop -= 1
        if n_stop == 0:
            plotter(params, file_tag=f"Iter_{i}_{N_iters}_FINAL", incl_jax=True)
            logging.info(f"Early stopping at iteration {i} with loss {total_loss}")
            break
    else:
        n_stop = 10
    last_loss = total_loss
    logging.info(f"Loss @ {i}/{N_iters} {total_loss} at parameters: {params}")

    if i % plt_freq == 0:
        plotter(params, file_tag=f"Iter_{i}_{N_iters}", incl_jax=True)

    # update the parameters using the optimizer
    updates, opt_state = optim.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    print(f"Iteration {i}/{N_iters}, Loss: {total_loss}, Parameters: {params}")

final_params = jnp.clip(params, param_mins, param_maxs)
final_material = material_parameters(final_params)
refresh_febio(final_material.copy(), F_arrs, P_arrs_interp)
final_loss = float(computeOverallLoss(final_params, F_arrs, P_arrs_interp))
with open("optimized_params.json", "w") as f:
    json.dump(final_material, f, indent=4)
logging.info("Final loss on fresh FEBio solutions: %.12g", final_loss)
print(f"Final loss on fresh FEBio solutions: {final_loss:.12g}")
