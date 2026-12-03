import numpy as np
import matplotlib.pyplot as plt
import math
import scipy as sp
from scipy.special import binom

from utils import create_symmetric_rank_one_tensor, symmetric_unfold, generate_gaussian_orthogonal_tensor_ensemble, symmetric_unfold_inverse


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
    overlap_th_curve = [(0 if tau <= 1 else 1) for tau in tau_list_hq]

    # Simulation spikes and overlaps
    overlap_curve = np.zeros((len(n_list), n_exp, n_points))

    for i, n in enumerate(n_list):

        # Generate a spike
        v = np.random.randn(n)
        v /= np.linalg.norm(v)
        dim = binom(q + n - 1, q) if symmetric_unfolding else n**q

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
                    _, eigenvectors = sp.linalg.eigh(matrix, subset_by_index=[dim - 1, dim - 1])
                else:
                    _, eigenvectors = sp.linalg.eigh((n * math.factorial(p - 1) / (math.factorial(q) * math.factorial(p - q) * binom(p - q + n - 1, p - q))) * matrix @ matrix.T, subset_by_index=[dim - 1, dim - 1])
                v_hat = eigenvectors[:, 0]
                if symmetric_unfolding:
                    v_hat = symmetric_unfold_inverse(v_hat, n, q, 0)
                matrix = v_hat.reshape(n, n**(q-1))
                v_hat = sp.linalg.eigh(matrix @ matrix.T, subset_by_index=[n - 1, n - 1])[1][:, 0]
                overlap = np.abs(np.dot(v_hat, v)) ** overlap_power
                overlap_curve[i, j, k] = overlap

    plt.figure(figsize=(9, 3))
    plt.plot(tau_list_hq, overlap_th_curve, linestyle="--", color="black", label="Theory")
    for i, (n, color) in enumerate(zip(n_list, ["tab:blue", "tab:gray", "tab:red"])):
        plt.plot(tau_list, np.mean(overlap_curve[i], axis=0), linestyle="-", color=color, label=f"n={n}")
        plt.fill_between(tau_list, np.mean(overlap_curve[i], axis=0) - np.std(overlap_curve[i], axis=0), np.mean(overlap_curve[i], axis=0) + np.std(overlap_curve[i], axis=0), color=color, alpha=.3)
    plt.legend()
    plt.show()
