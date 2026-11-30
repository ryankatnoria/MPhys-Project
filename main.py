import nb_ox
import ag_sio2
import matplotlib.pyplot as plt

# Solve both models
tN, RN, VN = nb_ox.simulate(return_voltage=True)
tA, RA, VA = ag_sio2.simulate(return_voltage=True)

# Memristor currents
IN = VN / RN  # mA
IA = VA / RA  # Normalised current

# Plot voltage and current waveforms
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(2, 2, figsize=(7, 3.5), sharex="col")

ax[0, 0].plot(tN*1e6, VN, color="tab:blue")
ax[1, 0].plot(tN*1e6, IN, color="tab:red")

ax[0, 1].plot(tA, VA, color="tab:blue")
ax[1, 1].plot(tA, IA, color="tab:red")

ax[0, 0].set(title="(a) NbO$_x$ - Pickett-Williams",
             ylabel="Device voltage (V)")
ax[0, 1].set(title="(b) Ag:SiO$_2$ - Ushakov et al.",
             ylabel="Device voltage (norm.)")
ax[1, 0].set(xlabel="Time (us)", ylabel="Current (mA)")
ax[1, 1].set(xlabel="Time (dimensionless)",
             ylabel="Current (norm.)")

for a in ax.flat:
    a.grid(alpha=0.25)

fig.tight_layout()
fig.savefig("Combined_oscillation_waveforms.pdf", bbox_inches="tight")
fig.savefig("Combined_oscillation_waveforms.png", dpi=300, bbox_inches="tight")
plt.show()
