import matplotlib.pyplot as plt
import numpy as np

# Ushakov et al. (2021), Figure 2(b) parameters
λ, q = 0.12, 1.265
RL, C = 300, 30/300
C_heat, k, T_bath = 0.18, 0.2, 0.3
η = 0

def voltage(t):
    return 1.0

def resistance(z):
    return np.cosh(z/λ)

def U_prime(z):
    return (-(z - 0.1)**2 + 0.001
            - 8*np.exp(-((z - 0.01)/0.05)**2)
            + (8/1.3)*(z/1.3)**7*np.exp(-(z/1.3)**8)
            + 100*z**99)

def simulate(return_temperature=False, return_voltage=False):
    dt = 0.001
    t = np.arange(0, 260 + dt, dt)

    z = np.empty(len(t))
    temperature = np.empty(len(t))
    V_history = np.empty(len(t))

    z[0] = 0.95
    T, V = T_bath, 0.0
    temperature[0] = T
    V_history[0] = V

    rng = np.random.default_rng(42)

    for i in range(len(t) - 1):
        R = resistance(z[i])

        dz = -U_prime(z[i]) - q*V
        dT = V**2/(C_heat*R) - k*(T - T_bath)
        dV = ((voltage(t[i]) - V)/RL - V/R)/C

        noise = np.sqrt(η * max(T, 0) * dt) * rng.normal()

        z[i+1] = z[i] + dz*dt + noise
        T += dT*dt
        V += dV*dt

        temperature[i+1] = T
        V_history[i+1] = V

    t_out = np.linspace(0, 260, 8000)
    R_out = resistance(np.interp(t_out, t, z))

    result = [t_out, R_out]

    if return_temperature:
        result.append(np.interp(t_out, t, temperature))

    if return_voltage:
        result.append(np.interp(t_out, t, V_history))

    return tuple(result)
