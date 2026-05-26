import jax
from jax import Array
from jax import numpy as jnp
jax.config.update("jax_enable_x64", True)


def fiberEnergy(C: Array, vec: Array, E: float, n: float) -> Array:
    rho0 = jnp.linalg.norm(vec)  # fiber length
    rho = jnp.sqrt((vec.T @ C @ vec.T))  # fiber length - deformed
    lf = rho / rho0  # fiber stretch
    energy = rho0 * E / (n - 1) * (1 / n * lf ** n - jnp.log(lf))
    return energy


def neoHookeanEnergy(C: Array, E: float, nu: float) -> Array:
    I1 = jnp.trace(C)
    J = jnp.linalg.det(C)**0.5
    mu = E / (2 * (1 + nu))
    lam = (nu * E) / ((1 + nu) * (1 - 2 * nu))
    energy = mu / 2 * (I1 - 3) - mu * jnp.log(J) + lam / 2 * (jnp.log(J))**2
    return energy


def Psi(C: Array, a: float, b: float, c: float,
        Ef: float, Ec: float, nc: float, nf: float,
        En: float, nu: float):
    av = jnp.array([a, 0, 0])
    bv = jnp.array([0, b, 0])
    cv = jnp.array([0, 0, c])

    p1 = av + bv + cv
    p2 = av - bv + cv
    p3 = av + bv - cv
    p4 = av - bv - cv

    psi_a = fiberEnergy(C, av, Ef, nf)
    psi_b = fiberEnergy(C, bv, Ef, nf)
    psi_c = fiberEnergy(C, cv, Ef, nf)

    psi_p1 = fiberEnergy(C, p1, Ec, nc)
    psi_p2 = fiberEnergy(C, p2, Ec, nc)
    psi_p3 = fiberEnergy(C, p3, Ec, nc)
    psi_p4 = fiberEnergy(C, p4, Ec, nc)

    psi_nh = neoHookeanEnergy(C, En, nu)

    psi_aniso = (psi_a + psi_b + psi_c + psi_p1 + psi_p2 + psi_p3 + psi_p4) * 2 / (a * b * c)
    return psi_aniso + psi_nh


def PK2(C: Array, a: float, b: float, c: float,
        Ef: float, Ec: float, nc: float, nf: float,
        En: float, nu: float):
    def energy(C):
        return Psi(C, a, b, c, Ef, Ec, nc, nf, En, nu)
    return 2 * jax.grad(energy)(C)


@jax.jit
def CauchyStress(C: Array, a: float, b: float, c: float,
                 Ef: float, Ec: float, nc: float, nf: float,
                 En: float, nu: float):
    PK2_stress = PK2(C, a, b, c, Ef, Ec, nc, nf, En, nu)
    J = jnp.linalg.det(C)**0.5
    return (PK2_stress @ C) / J


# print(CauchyStress(jnp.eye(3), 1, 1, 1, 1, 1, 2, 2, 1, 0.3))
