import numpy as np
import matplotlib.pyplot as plt
import math
import scipy as sp
from scipy.special import binom

from utils import create_symmetric_rank_one_tensor, symmetric_unfold, generate_gaussian_orthogonal_tensor_ensemble


if __name__ == "__main__":

    np.random.seed(42)

    # Parameters
    p = 4
    q = 2
    if q > p / 2:
        raise ValueError("q cannot be larger than p / 2")
    n_exp, n_points = 10, 20
    tau_list = np.linspace(0, 2.5, n_points)
    tau_list_hq = np.linspace(0, 2.5, 1000)
    n_list = [20, 50, 100]
    overlap_power = 1
    symmetric_unfolding = True

    # Constants
    if p == 2 * q:  # square unfolding
        alpha = np.sqrt(math.factorial(q) / math.factorial(p - 1))
    else:  # disproportionate unfolding
        alpha = (math.factorial(q) * math.factorial(p - q)) ** (1 / 4) / (math.factorial(p - 1)) ** (1 / 2)

    # Generate theoretical curves
    if p == 2 * q:
        eigval_th_curve = [(2 if tau <= 1 else tau + 1 / tau) for tau in tau_list_hq]
        overlap_th_curve = [(0 if tau <= 1 else np.sqrt(1 - 1 / tau**2)**overlap_power) for tau in tau_list_hq]
    else:
        eigval_th_curve = [(2 if tau <= 1 else tau**2 + 1 / tau**2) for tau in tau_list_hq]
        overlap_th_curve = [(0 if tau <= 1 else np.sqrt(1 - 1 / tau**4)**overlap_power) for tau in tau_list_hq]

    # Simulation spikes and overlaps
    eigval_curve = np.zeros((len(n_list), n_exp, n_points))
    overlap_curve = np.zeros((len(n_list), n_exp, n_points))

    for i, n in enumerate(n_list):

        # Generate a spike
        v = np.random.randn(n)
        v /= np.linalg.norm(v)
        dim = binom(q + n - 1, q) if symmetric_unfolding else n**q
        v_true = symmetric_unfold(create_symmetric_rank_one_tensor(v, q), q)[0] if symmetric_unfolding else create_symmetric_rank_one_tensor(v, q).flatten()

        for j in range(n_exp):

            # Generate a symmetric Gaussian noise tensor
            noise_tensor = generate_gaussian_orthogonal_tensor_ensemble(p, n)

            for k, tau in enumerate(tau_list):
                print(tau)

                # Add spike
                tensor = tau * alpha * n**((p - 2) / 4) * create_symmetric_rank_one_tensor(v, p) + noise_tensor

                # Unfold the tensor into a matrix
                matrix = symmetric_unfold(tensor, q)[0] if symmetric_unfolding else tensor.reshape(n**q, n**(p-q))

                # Compute eigenvalue and overlap
                if p == 2 * q:
                    eigenvalues, eigenvectors = sp.linalg.eigh(matrix, subset_by_index=[dim - 1, dim - 1])
                else:
                    eigenvalues, eigenvectors = sp.linalg.eigh((n * math.factorial(p - 1) / (math.factorial(q) * math.factorial(p - q) * binom(p - q + n - 1, p - q))) * matrix @ matrix.T, subset_by_index=[dim - 1, dim - 1])
                lbda_hat, v_hat = eigenvalues[0], eigenvectors[:, 0]
                overlap = np.abs(np.dot(v_hat, v_true)) ** overlap_power

                # Add to the lists of results
                if p == 2 * q:
                    eigval_curve[i, j, k] = lbda_hat / (alpha * n**((p - 2) / 4))
                else:
                    eigval_curve[i, j, k] = (lbda_hat - 1) / np.sqrt(binom(q + n - 1, q) / binom(p - q + n - 1, p - q))
                overlap_curve[i, j, k] = overlap

    fig, axes = plt.subplots(2, 1, sharex=True)
    axes[0].plot(tau_list_hq, tau_list_hq, linestyle="--", color="tab:gray", label="True")
    axes[0].plot(tau_list_hq, eigval_th_curve, linestyle="--", color="black", label="Spiked")
    axes[1].plot(tau_list_hq, overlap_th_curve, linestyle="--", color="black", label="Theory")
    for i, (n, color) in enumerate(zip(n_list, ["tab:blue", "tab:gray", "tab:red"])):
        axes[0].plot(tau_list, np.mean(eigval_curve[i], axis=0), linestyle="-", color=color, label=f"n={n}")
        axes[0].fill_between(tau_list, np.mean(eigval_curve[i], axis=0) - np.std(eigval_curve[i], axis=0), np.mean(eigval_curve[i], axis=0) + np.std(eigval_curve[i], axis=0), color=color, alpha=.3)
        axes[1].plot(tau_list, np.mean(overlap_curve[i], axis=0), linestyle="-", color=color, label=f"n={n}")
        axes[1].fill_between(tau_list, np.mean(overlap_curve[i], axis=0) - np.std(overlap_curve[i], axis=0), np.mean(overlap_curve[i], axis=0) + np.std(overlap_curve[i], axis=0), color=color, alpha=.3)
    axes[0].legend(); axes[1].legend()
    plt.show()

    # Simulation histogram
    if p == 2 * q:
        semicircle_list_hq = np.linspace(-2, 2, 1000)
        semicircle_curve = np.sqrt(np.maximum(0, 4 - semicircle_list_hq**2)) / (2 * np.pi)
        eigval_th_curve = semicircle_curve if symmetric_unfolding else (1 / math.factorial(q)) * semicircle_curve
        n = 100
        tensor = generate_gaussian_orthogonal_tensor_ensemble(p, n)
        matrix = symmetric_unfold(tensor, q)[0] if symmetric_unfolding else tensor.reshape(n**q, n**(p-q))
        eigval = sp.linalg.eigvalsh(matrix) / (alpha * n**((p - 2) / 4))
        plt.figure()
        plt.plot(semicircle_list_hq, semicircle_curve, linestyle="--", color="black", linewidth=2, label="Limiting Spectral Distribution")
        plt.hist(eigval, bins=35, range=(-2.5, 2.5), density=True, alpha=0.7, edgecolor="black", facecolor='tab:gray', label=f"n={n}")
        plt.legend()
        plt.ylim(0, 0.6)
        plt.show()
