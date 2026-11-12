import jax.numpy as jnp
from jax import jit, vmap, grad


@jit
def sigmoid(x):
    return 1 / (1 + jnp.exp(-x))


@jit
def energyFunc(C, theta, delta, Ea, Ed, ma, md, En, nu):
    # compute alpha_1 and alpha_2 from theta and delta, then remove theta and delta from the dictionary
    alpha1 = jnp.sin(theta) * jnp.cos(delta)
    alpha2 = jnp.sin(theta) * jnp.sin(delta)
    alpha3 = jnp.cos(theta)
    phi_f = 0.1
    phi_n = 1 - phi_f
    prefactor_f = phi_f / (alpha1 + alpha2 + alpha3 + 4.0)
    Q = jnp.eye(3, 3)

    a1 = Q[:, 0]
    a2 = Q[:, 1]
    a3 = Q[:, 2]

    d1 = (alpha1 * a1 + alpha2 * a2 + alpha3 * a3)
    d1 /= jnp.linalg.norm(d1)  # Normalize the vector
    d2 = (alpha1 * a1 - alpha2 * a2 + alpha3 * a3)
    d2 /= jnp.linalg.norm(d2)  # Normalize the vector
    d3 = (alpha1 * a1 + alpha2 * a2 - alpha3 * a3)
    d3 /= jnp.linalg.norm(d3)  # Normalize the vector
    d4 = (alpha1 * a1 - alpha2 * a2 - alpha3 * a3)
    d4 /= jnp.linalg.norm(d4)  # Normalize the vector

    def computeInvariantI4(vec):
        return vec @ C @ vec

    I4_a1 = computeInvariantI4(a1)
    I4_a2 = computeInvariantI4(a2)
    I4_a3 = computeInvariantI4(a3)
    I4_d1 = computeInvariantI4(d1)
    I4_d2 = computeInvariantI4(d2)
    I4_d3 = computeInvariantI4(d3)
    I4_d4 = computeInvariantI4(d4)

    def fiberEnergy(I4, E, m, alpha):
        I4c = jnp.clip(I4, 1E-6, None)  # Ensure I4 is at least 1.0
        return E / (2 * (2 * m - 1)) * (1 / m * I4c**m - jnp.log(I4c)) * alpha

    W_a1 = fiberEnergy(I4_a1, Ea, ma, alpha1)
    W_a2 = fiberEnergy(I4_a2, Ea, ma, alpha2)
    W_a3 = fiberEnergy(I4_a3, Ea, ma, alpha3)
    W_d1 = fiberEnergy(I4_d1, Ed, md, 1.0)
    W_d2 = fiberEnergy(I4_d2, Ed, md, 1.0)
    W_d3 = fiberEnergy(I4_d3, Ed, md, 1.0)
    W_d4 = fiberEnergy(I4_d4, Ed, md, 1.0)

    W_fibers = prefactor_f * (W_a1 + W_a2 + W_a3 + W_d1 + W_d2 + W_d3 + W_d4)
    I1 = jnp.trace(C)
    J = jnp.sqrt(jnp.linalg.det(C))
    # neo-Hookean isotropic energy
    mu = En / (2 * (1 + nu))
    lam = En * nu / ((1 + nu) * (1 - 2 * nu))
    W_nh = mu / 2 * (I1 - 3) - mu * jnp.log(J) + lam / 2 * (jnp.log(J))**2

    return W_fibers + phi_n * W_nh  # Assuming isotropic energy is neohookean


@jit
def computePK2(C, theta, delta, Ea, Ed, ma, md, En, nu) -> jnp.ndarray:
    dW_dC = grad(lambda C: energyFunc(C, theta, delta, Ea, Ed, ma, md, En, nu))(C)
    return 2 * dW_dC


@jit
def computePK1(F, theta, delta, Ea, Ed, ma, md, En, nu) -> jnp.ndarray:
    C = F.T @ F
    S = computePK2(C, theta, delta, Ea, Ed, ma, md, En, nu)
    return F @ S


@jit
def computePK1_batch(F_arr, theta, delta, Ea, Ed, ma, md, En, nu) -> jnp.ndarray:
    def lamdbda(F): return computePK1(F, theta, delta, Ea, Ed, ma, md, En, nu)
    return vmap(lamdbda)(F_arr)
