#%%
# Time series plotting for a VCSEL model

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from scipy.constants import hbar, c
from pathlib import Path
# Make the repositorys ``examples`` package available to scripts and notebooks.
import sys

_path_search_starts = [Path.cwd().resolve()]
if "__file__" in globals():
    _path_search_starts.append(Path(__file__).resolve().parent)
_repo_root = next(
    (candidate for start in _path_search_starts for candidate in (start, *start.parents)
     if (candidate / "examples" / "_paths.py").is_file()),
    None,
)
if _repo_root is None:
    raise ModuleNotFoundError(
        "Could not locate the vcsel_lib repository root containing examples/_paths.py."
    )
sys.path.insert(0, str(_repo_root))
from vcsel_lib import VCSEL

for _module_name in tuple(sys.modules):
    if _module_name == "examples" or _module_name.startswith("examples."):
        del sys.modules[_module_name]


try:
    from examples._paths import BASICS_RESULTS_DIR
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from examples._paths import BASICS_RESULTS_DIR


rc('font', **{'family': 'sans-serif', 'sans-serif': ['Helvetica']})
rc('text', usetex=True)
plt.rc('font', family='serif')

# --- Parameters ---
alpha = 2
tau_p = 5.4e-12
tau_n = 0.25e-9
g0 = 8.75e-4 * 1e9
N0 = 2.86e5
s = 4e-6
q = 1.602e-19
beta = 1.e-3
tau = 1e-9  # delay (s)
eta = 0.9
current_threshold = 3
I = eta * current_threshold * q / tau_n * (N0 + 1 / (g0 * tau_p))
lam = 910e-9

self_feedback = 0.0
coupling = 1.0

N_lasers = 300
coupling_scheme = 'CUSTOM'
detuning = 1.0 # detuning (GHz)
delta = detuning * 2 * np.pi * 1e9
delta_dist = delta / 2 * np.linspace(-1, 1, N_lasers)

dt = .1 * tau_p
Tmax = 5.0e-7
kappa_c_final = 10e9
noise_amplitude = 0.0
n_iterations = 1
aMAT = np.ones((N_lasers, N_lasers)) - np.eye(N_lasers)
phi_p_vals = np.array([np.pi])
ramp_shape_tau = 10
noise_ramp_10_90_tau = 2.0
smooth_freqs = True

omega0 = 2 * np.pi * c / lam

steps = int(np.round(Tmax / dt)) + 1
time_arr = np.arange(steps, dtype=float) * dt
Tmax = time_arr[-1]
delay_steps = int(tau / dt)
# Budget about 96 MB for stored float64 states and frequencies combined.
# This stride only changes saved output, never the integration timestep.
max_saved_samples = max(1, 3_000_000 // (N_lasers * n_iterations))
save_every = (steps + max_saved_samples - 1) // max_saved_samples

noise_start = 1.0

# Build the normalized topology once. Every link shares the same ramp.
kappa_matrix = VCSEL.build_coupling_matrix(
    time_arr=np.array([0.0]),
    kappa_initial=kappa_c_final,
    kappa_final=kappa_c_final,
    N_lasers=N_lasers,
    ramp_start=5.0,
    ramp_shape=ramp_shape_tau,
    tau=tau,
    scheme=coupling_scheme,
    aMAT=aMAT,
)[0]
kappa_ramp = VCSEL.cosine_ramp(time_arr, t_start=5.0*tau, rise_10_90=ramp_shape_tau*tau)

phys = {
    'tau_p': tau_p,
    'tau_n': tau_n,
    'g0': g0,
    'N0': N0,
    'N_bar': N0 + 1/(g0*tau_p),
    's': s,
    'beta': beta,
    'kappa_c_mat': kappa_matrix,
    'phi_p_mat': np.ones(shape=(n_iterations,N_lasers,N_lasers))*phi_p_vals[:,None,None],
    'I': I,
    'q': q,
    'alpha': alpha,
    'delta': delta_dist,
    'coupling': coupling,
    'self_feedback': self_feedback,
    'noise_amplitude': noise_amplitude,
    'dt': dt,
    'Tmax': Tmax,
    'tau': tau,
    'N_lasers': N_lasers,
    'save_every': save_every,
}

kappa_max = 20e9

vcsel = VCSEL(phys)
nd = vcsel.scale_params()

nd['kappa_ramp'] = kappa_ramp


def noise_ramp(t):
    return VCSEL.cosine_ramp(
        np.array([t]),
        t_start=noise_start * tau,
        rise_10_90=noise_ramp_10_90_tau * tau,
        kappa_initial=0.0,
        kappa_final=noise_amplitude,
    )[0]


# Keep scalar zero from scale_params so ABM4 can use the deterministic kernel.
if noise_amplitude != 0:
    nd['noise_amplitude'] = noise_ramp

history, freq_hist, eq, _ = vcsel.generate_history(nd, shape='FR', n_cases=n_iterations)

t, y, freqs = vcsel.integrate(history, nd=nd, progress=True, max_iter=1, smooth_freqs=smooth_freqs, integration_scheme='ABM4')

# ----------------- INITIALIZATION -----------------
N_lasers = y.shape[1] // 3
S_all = y[:, 1::3, :]     # (n_cases, N_lasers, steps)
phi_all = y[:, 2::3, :]   # (n_cases, N_lasers, steps)

# Phase derivatives per case (GHz), with initial delay steps filled from history
dphi_all = freqs * 1e-9 / (2*np.pi*tau_p)
save_every = int(max(1, nd.get('save_every', 1)))
if save_every > 1:
    freq_hist_plot = freq_hist[:, :, ::save_every]
else:
    freq_hist_plot = freq_hist
hist_len = min(freq_hist_plot.shape[2], dphi_all.shape[2])
dphi_all[:, :, :hist_len] = freq_hist_plot[:, :, :hist_len]

show_uncertainty = noise_amplitude > 0
dphi_mean = dphi_all[0] if n_iterations == 1 else dphi_all.mean(axis=0)
S_mean = S_all[0] if n_iterations == 1 else S_all.mean(axis=0)
if show_uncertainty:
    dphi_std = dphi_all.std(axis=0)
    S_std = S_all.std(axis=0)

# Sum one laser at a time to avoid storing a complex field for every trace.
E_tot_cases = np.zeros((n_iterations, len(t)), dtype=complex)
for i in range(N_lasers):
    E_tot_cases += np.sqrt(S_all[:, i]) * np.exp(1j * phi_all[:, i])

plot_dir = BASICS_RESULTS_DIR
plot_dir.mkdir(parents=True, exist_ok=True)

# ----------------- PLOTTING -----------------
fig, axs = plt.subplots(3, 1, figsize=(14, 14), dpi=200, sharex=True)
time_plot = t * 1e6

# -------- 1) Phase derivatives (mean ± std) --------
for i in range(N_lasers):
    axs[0].plot(time_plot, dphi_mean[i], linewidth=2, label=rf'$\dot{{\phi}}_{i+1}$')
    if show_uncertainty:
        axs[0].fill_between(time_plot, dphi_mean[i] - dphi_std[i],
                            dphi_mean[i] + dphi_std[i], alpha=0.3)

axs[0].set_xlabel(r'Time ($\mu s$)', fontsize=22)
axs[0].set_ylabel(r'$\dot{\phi}$ (GHz)', fontsize=22)
if N_lasers <= 4:
    axs[0].legend(loc='upper right', fontsize=14)
# axs[0].set_ylim(-12,5)
axs[0].grid(True, alpha=0.2)
axs[0].axvspan(0, 2*delay_steps*dt*1e6, color='gray', alpha=0.2)
axs[0].tick_params(axis='both', which='major', labelsize=18)
axs[0].set_title(
    rf'$\kappa_c$: $0 \rightarrow {kappa_c_final*1e-9:.0f}$ ns$^{{-1}}$',
    fontsize=24,
    pad=20,
)


# -------- 2) Wrapped pairwise phase differences, all trajectories --------
pair_colors = plt.get_cmap("tab10")(np.linspace(0.0, 1.0, max(N_lasers, 1)))
for j in range(1, N_lasers):
    i, pair_index = 0, j - 1
    for case_index in range(n_iterations):
        axs[1].plot(
            time_plot,
            np.angle(np.exp(1j * (phi_all[case_index, j] - phi_all[case_index, i]))),
            color=pair_colors[pair_index],
            linewidth=0.6,
            alpha=1,
        )
    axs[1].plot(
        [],
        [],
        color=pair_colors[pair_index],
        linewidth=2,
        label=rf'$\Delta \phi_{{{j+1},{i+1}}}=\phi_{j+1}-\phi_{i+1}$',
    )

axs[1].set_xlabel(r'Time ($\mu s$)', fontsize=22)
axs[1].set_ylabel(r"wrapped $\Delta \phi$ (rad)", fontsize=22)
axs[1].set_ylim(-np.pi, np.pi)
axs[1].set_yticks([-np.pi, 0.0, np.pi])
axs[1].set_yticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
axs[1].grid(True, alpha=0.2)
axs[1].axvspan(0, 2*delay_steps*dt*1e6, color='gray', alpha=0.2)
axs[1].tick_params(axis='both', which='major', labelsize=18)

if N_lasers <= 4:
    axs[1].legend(loc='lower right', fontsize=14)

# -------- 3) Photon numbers (mean ± std) --------
# Convert nondimensional intensities to optical power (mW) using free-running outcoupling scale 1/tau_p.
intensity_to_mW = 1e3 * hbar * omega0 / (g0 * tau_n * tau_p)

for i in range(N_lasers):
    S_mean_mW = S_mean[i, :] * intensity_to_mW
    axs[2].plot(time_plot, S_mean_mW, linewidth=2, label=f'$P_{i+1}$')
    if show_uncertainty:
        S_std_mW = S_std[i, :] * intensity_to_mW
        axs[2].fill_between(time_plot, S_mean_mW - S_std_mW, S_mean_mW + S_std_mW, alpha=0.3)

# Total field (mean plus min/max envelope)
E_tot_power = np.abs(E_tot_cases)**2
E_tot_mean = np.mean(E_tot_power, axis=0)
E_tot_cases_mW = E_tot_power * intensity_to_mW
E_tot_mean_mW = E_tot_mean * intensity_to_mW
E_tot_min_mW = np.min(E_tot_cases_mW, axis=0)
E_tot_max_mW = np.max(E_tot_cases_mW, axis=0)
if show_uncertainty:
    axs[2].plot(time_plot, E_tot_min_mW, color='g', linestyle='--', linewidth=1.4, alpha=0.75, label=r'$\min P_{\rm tot}$')
    axs[2].plot(time_plot, E_tot_max_mW, color='g', linestyle=':', linewidth=1.8, alpha=0.75, label=r'$\max P_{\rm tot}$')
axs[2].plot(time_plot, E_tot_mean_mW, 'g', linewidth=2.5, label=r'$\langle P_{\rm tot}\rangle$')

axs[2].set_xlabel(r'Time ($\mu s$)', fontsize=22)
if N_lasers <= 4:
    axs[2].legend(loc='upper right', fontsize=14)
axs[2].grid(True, alpha=0.2)
axs[2].axvspan(0, 2*delay_steps*dt*1e6, color='gray', alpha=0.2)
axs[2].tick_params(axis='both', which='major', labelsize=18)
axs[2].set_ylabel(r'Output Power (mW)', fontsize=22)

# Optional twin axis
ax2 = axs[2].twinx()
ax2.set_ylabel(r'Coupling Power ($\mu$W)', color='black', fontsize=20)
ax2.tick_params(axis='y', labelcolor='black', labelsize=18)
time_idx = np.round(t / (nd["dt"] * nd["tau_p"])).astype(int)
time_idx = np.clip(time_idx, 0, kappa_ramp.size - 1)
kappa_plot = kappa_matrix[0, 1] * kappa_ramp[time_idx]
P_c = hbar * omega0 * kappa_plot * nd['sbar'] / (g0 * tau_n)
P_c_uW = P_c * 1e6
ax2.plot(time_plot, P_c_uW, 'k--', alpha=0.5, linewidth=2)
ax2.set_ylim(0, P_c_uW.max() * 1.5)

plt.tight_layout()
summary_plot_path = plot_dir / "simple_example_summary.png"
fig.savefig(summary_plot_path, bbox_inches="tight")
plt.show()
plt.close(fig)
