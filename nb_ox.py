
import numpy as np
from scipy.integrate import solve_ivp

# Device parameters
L, r = 20e-9, 30e-9
rho_i, rho_m = 7e-3, 1e-4
k_th, DT = 1.5, 784
c_v, h_tr = 2.6e6, 1.6e8

# Circuit parameters
RL, C = 4200, 23e-12
Re, RM = 2700, 50


def voltage(t):
    return 1.8


def resistance(u):
    u = np.clip(u, 1e-5, 0.999)
    return rho_i * L / (np.pi * r**2 *
            (1 + (rho_i / rho_m - 1) * u**2))


def model(t, y):
    u, Vc = y
    x = np.clip(u, 1e-5, 0.999)
    R = resistance(x)

    # Current through the memristor
    I = Vc / (R + Re + RM)

    gamma = 2 * np.pi * L * k_th / np.log(1/x)
    logx = np.log(x)

    dHdu = np.pi * L * r**2 * (
        c_v * DT * (1 - x**2 + 2*x**2*logx)
        / (2*x*logx**2) + 2*h_tr*x
    )

    du = (I**2*R - gamma*DT) / dHdu

    if (u <= 1e-5 and du < 0) or (u >= 0.999 and du > 0):
        du = 0

    # Capacitor voltage
    dV = ((voltage(t) - Vc)/RL - I)/C

    return [du, dV]


def simulate(return_voltage=False):
    t = np.linspace(0, 2e-6, 20000)

    s = solve_ivp(
        model, (0, t[-1]), [0.001, 0],
        t_eval=t, method="BDF",
        rtol=1e-6, atol=[1e-9, 1e-8],
        max_step=0.4e-9
    )

    assert s.success, s.message

    R = resistance(s.y[0])
    I = s.y[1] / (R + Re + RM)
    V_device = I * R

    if return_voltage:
        return t, R/1000, V_device

    return t, R/1000
