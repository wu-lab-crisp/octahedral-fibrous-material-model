import json
import logging

import jax
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import numpy as jnp
from scipy.interpolate import interp1d

from biax_simulator import runBiaxialSimulation
from jaxModel import CauchyStress

# %% Load and pre-process the experimental data
# logger setup
logging.basicConfig(
    filename="optimization_hybrid_trans_iso.log",
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# load experimental data
circ_data = np.loadtxt("./dataset/circ_smooth.csv", delimiter=",", skiprows=1)
radial_data = np.loadtxt("./dataset/rad_smooth.csv", delimiter=",", skiprows=1)

# create interpolation functions --- stretch IN, stress OUT
# --- experimental data
exp_Fc = circ_data[:, 0]  # stretch in circumferential direction
exp_sc = circ_data[:, 1]  # stress in circumferential direction
exp_Fr = radial_data[:, 0]  # stretch in radial direction
exp_sr = radial_data[:, 1]  # stress in radial direction

# interp of experimental data
circ_interp = interp1d(exp_Fc, exp_sc, kind="linear")
radial_interp = interp1d(exp_Fr, exp_sr, kind="linear")

max_Fc = max(exp_Fc)  # maximum circumferential stretch in the experimental data
max_sc = max(exp_sc)  # maximum circumferential stress in the experimental data
max_Fr = max(exp_Fr)  # maximum radial stretch in the experimental data
max_sr = max(exp_sr)  # maximum radial stress in the experimental data


def trim_data(F_c, s_c, F_r, s_r):  # trim the data so that the stretch values are within the range of the experimental data
    # trim the data so that the stretch values are within the range of the experimental data
    circ_indices = F_c <= max_Fc  # & (s_c <= max_sc)
    F_c = F_c[circ_indices]
    s_c = s_c[circ_indices]
    radial_indices = F_r <= max_Fr  # & (s_r <= max_sr)
    F_r = F_r[radial_indices]
    s_r = s_r[radial_indices]
    return F_c, s_c, F_r, s_r


# %% Define optization problem and associated functions

param_ids = ["a", "b", "c", "Ef", "Ec", "nf", "nc", "En", "nu"]
# bounds on the parameter value --- avoid bad values.
# FEBio will complain if a, b, c, Ef, Ec, En <= 0, nf, nc < 2, nu >= 0.5
param_mins = jnp.array([0.01, 0.01, 0.01, 0.01, 0.01, 2, 2, 0.01, 0.01])
param_maxs = jnp.array([np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, 0.5])


def loss(F: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    p_loss = jnp.sum(jnp.maximum(param_mins - params, 0) * 1e6)
    p_loss += jnp.sum(jnp.maximum(params - param_maxs, 0) * 1e6)

    C = jnp.array([f.T @ f for f in F])  # right Cauchy-Green deformation tensor
    # predicted stress from the jax model
    s_pred = jax.vmap(lambda C: CauchyStress(C, *params))(C) / 1000  # convert to kPa

    # extract the circumferential and radial stresses
    s_circ_p = s_pred[:, 0, 0]
    s_rad_p = s_pred[:, 1, 1]
    s_normal_p = s_pred[:, 2, 2]

    # trim the values
    f_circ, s_circ_p, f_rad, s_rad_p = trim_data(F[:, 0, 0], s_circ_p, F[:, 1, 1], s_rad_p)
    s_circ_t = circ_interp(f_circ)  # true data
    s_rad_t = radial_interp(f_rad)  # true data

    # compute stress loss
    s_loss_circ = jnp.mean((s_circ_p - s_circ_t) ** 2)
    s_loss_radial = jnp.mean((s_rad_p - s_rad_t) ** 2)
    s_loss_normal = jnp.mean(s_normal_p**2)  # should be close to zero if everything is correct
    # more weight to normal as that should be zero
    s_loss = s_loss_circ + s_loss_radial + s_loss_normal

    # penalize the difference between b and c to encourage isotropy
    transverse_loss = (params[1] - params[2]) ** 2

    total_loss = s_loss + p_loss + transverse_loss * 1000

    return total_loss


# %% Define optimization step and loop
# set up optimizer
lr = optax.exponential_decay(init_value=0.5, transition_steps=100,
                             decay_rate=0.90, end_value=0.1, staircase=True)
optim = optax.adam(learning_rate=lr)
params = jnp.array([10, 4, 4, 200, 200, 20, 20, 50, 0.4])  # initial guess
opt_state = optim.init(params)


def step(F_arr, params, opt_state):
    def loss_fn(p):
        return loss(F_arr, p)

    loss_value, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = optim.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_value


def plotter(params: jnp.ndarray, iter_info: str, loss_val: int):
    params_l = jnp.clip(params, param_mins, param_maxs)  # clip the parameters to be within bounds
    p_dict = {p: float(v) for (p, v) in zip(param_ids, params_l)}

    sim_data = runBiaxialSimulation(p_dict)
    if sim_data is None:
        raise RuntimeError(f"Simulation failed, cannot compute objective function at {p_dict}")

    F_c = sim_data["Fxx"].to_numpy()  # assuming Fxx corresponds to circumferential stress
    F_r = sim_data["Fyy"].to_numpy()  # assuming Fyy corresponds to radial stress
    s_c = sim_data["sxx"].to_numpy() / 1000  # stretch in circumferential direction
    s_r = sim_data["syy"].to_numpy() / 1000  # stretch in radial direction

    # interpolate from the experimental data to compute R2 score
    F_ct, S_ct, F_rt, S_rt = trim_data(F_c, s_c, F_r, s_r)  # fitted data
    s_ci = circ_interp(F_ct)  # true data -- circumferential
    s_ri = radial_interp(F_rt)  # true data -- radial

    # compute R2 score for circumferential and radial directions
    r2_circ = 1 - np.sum((s_ci - S_ct) ** 2) / np.sum((s_ci - np.mean(s_ci)) ** 2)
    r2_rad = 1 - np.sum((s_ri - S_rt) ** 2) / np.sum((s_ri - np.mean(s_ri)) ** 2)

    p_dict["R2_circ"] = float(r2_circ)
    p_dict["R2_rad"] = float(r2_rad)
    with open("optimized_params_hybrid_trans_iso.json", "w") as f:
        json.dump(p_dict, f, indent=4)

    plt.clf()
    plt.plot(exp_Fc, exp_sc, "r.", alpha=0.5, label="Experimental Circumferential")
    plt.plot(exp_Fr, exp_sr, "b.", alpha=0.5, label="Experimental Radial")
    plt.plot(F_c, s_c, "r--", lw=2, label="Optimized Circumferential -- FEB")
    plt.plot(F_r, s_r, "b--", lw=2, label="Optimized Radial -- FEB")
    plt.plot(F_ct, S_ct, "r-", lw=8, label="Optimized Circumferential -- F/T", alpha=0.3)
    plt.plot(F_rt, S_rt, "b-", lw=8, label="Optimized Radial -- F/T", alpha=0.3)
    plt.scatter(F_ct, s_ci, c="r", marker="x", label="Exp/Pts", alpha=0.3)
    plt.scatter(F_rt, s_ri, c="b", marker="x", label="Exp/Pts", alpha=0.3)

    plt.title(f"Iter: {iter_info} Loss: {loss_val}, R2 (C/R): {r2_circ:.2f}, {r2_rad:.2f}")
    plt.xlabel("Stretch")
    plt.ylabel("Stress")
    plt.legend()
    plt.ylim(0, max(max_sc, max_sr) * 1.1)
    # plt.show()
    plt.savefig("optimization_result_hybrid_trans_iso.png")


loss_value = 1e9
N_iters = 5000
# dummy F array for the first iteration since we don't have a simulation output yet
F_arr = jnp.ones((10, 3, 3))

early_stop_patience = 10
last_loss = loss_value
for i in range(N_iters):
    if i % 2 == 0:  # FEA side simulation --- run frequently
        print("Updating F_arr by running the simulation with parameters: ", params)
        last_params = params
        params_c = jnp.clip(params, param_mins, param_maxs)  # clip to avoid out-of-bound params
        sim_out = runBiaxialSimulation({p: float(v) for (p, v) in zip(param_ids, params_c)},
                                       auto_skip=True)

        if sim_out is None:
            raise RuntimeError(f"Simulation failed, cannot run with params: {params_c}")

        fxx = sim_out["Fxx"].to_numpy()
        fyy = sim_out["Fyy"].to_numpy()
        fzz = sim_out["Fzz"].to_numpy()
        # update the deformation gradient array for the next optimization step
        F_arr = jnp.array([jnp.diag(d) for d in np.c_[fxx, fyy, fzz]])

    params, opt_state, loss_value = step(F_arr, params, opt_state)
    if jnp.abs(last_loss - loss_value) < 1e-3:
        early_stop_patience -= 1
        if early_stop_patience == 0:
            plotter(params, iter_info=f"Iter {i} / {N_iters}", loss_val=int(loss_value))
            logging.info(f"Early stopping at iteration {i} with loss {loss_value}")
            break
    else:
        early_stop_patience = 10
    last_loss = loss_value

    logging.info(f"Loss @ {i}/{N_iters} {loss_value} at parameters: {params}")

    if i % 25 == 0:
        plotter(params, iter_info=f"Iter {i} / {N_iters}", loss_val=int(loss_value))
