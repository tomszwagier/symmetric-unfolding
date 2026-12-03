import numpy as np
import matplotlib.pyplot as plt
import math
import scipy as sp
from scipy.special import binom
from scipy.stats import ortho_group

from utils import create_symmetric_rank_one_tensor, symmetric_unfold, generate_gaussian_orthogonal_tensor_ensemble


if __name__ == "__main__":

    np.random.seed(42)

    # Parameters
    p = 4
    q = 2
    r = 4
    n_exp, n_points = 10, 20
    tau_list = np.linspace(0, 5, n_points)
    tau_list_hq = np.linspace(0, 5, 1000)
    n_list = [20, 50, 100]
    symmetric_unfolding = True

    # Constants
    alpha = np.sqrt(math.factorial(q) / math.factorial(p - 1))

    # Generate theoretical curves
    lbda_list = np.linspace(0.5, 2, num=r)
    overlap_th_curve = [np.sqrt(np.sum([0 if (tau * lbda) <= 1 else 1 - 1 / (tau * lbda)**2 for lbda in lbda_list]) / r) for tau in tau_list_hq]

    # Simulation spikes and overlaps
    overlap_curve = np.zeros((len(n_list), n_exp, n_points))

    for i, n in enumerate(n_list):

        # Generate spikes
        v_list = ortho_group.rvs(n)[:, :r].T
        dim = binom(q + n - 1, q) if symmetric_unfolding else n**q
        V_true = np.array([symmetric_unfold(create_symmetric_rank_one_tensor(v, q), q)[0] if symmetric_unfolding else create_symmetric_rank_one_tensor(v, q).flatten() for v in v_list]).T
        for j in range(n_exp):

            # Generate a symmetric Gaussian noise tensor
            noise_tensor = generate_gaussian_orthogonal_tensor_ensemble(p, n)

            for k, tau in enumerate(tau_list):
                print(tau)

                # Add spike
                tensor = tau * alpha * n**((p - 2) / 4) * np.sum([lbda * create_symmetric_rank_one_tensor(v, p) for (lbda, v) in zip(lbda_list, v_list)], axis=0) + noise_tensor

                # Unfold the tensor into a matrix
                matrix = symmetric_unfold(tensor, q)[0] if symmetric_unfolding else tensor.reshape(n**q, n**(p-q))

                # Compute eigenvalue and overlap
                _, V_hat = sp.linalg.eigh(matrix, subset_by_index=[dim - r, dim - 1])
                overlap = np.sqrt(np.linalg.norm(V_hat.T @ V_true, ord='fro')**2 / r)
                overlap_curve[i, j, k] = overlap

    plt.figure(figsize=(9, 3))
    plt.plot(tau_list_hq, overlap_th_curve, linestyle="--", color="black", label="Theory")
    for i, (n, color) in enumerate(zip(n_list, ["tab:blue", "tab:gray", "tab:red"])):
        plt.plot(tau_list, np.mean(overlap_curve[i], axis=0), linestyle="-", color=color, label=f"n={n}")
        plt.fill_between(tau_list, np.mean(overlap_curve[i], axis=0) - np.std(overlap_curve[i], axis=0), np.mean(overlap_curve[i], axis=0) + np.std(overlap_curve[i], axis=0), color=color, alpha=.3)
    plt.legend()
    plt.show()

    # Simulation histogram
    semicircle_list_hq = np.linspace(-2, 2, 1000)
    semicircle_curve = np.sqrt(np.maximum(0, 4 - semicircle_list_hq**2)) / (2 * np.pi)
    eigval_th_curve = semicircle_curve if symmetric_unfolding else (1 / math.factorial(q)) * semicircle_curve
    n = 100
    v_list = ortho_group.rvs(n)[:, :r].T
    tensor = 5 * alpha * n**((p - 2) / 4) * np.sum([lbda * create_symmetric_rank_one_tensor(v, p) for (lbda, v) in zip(lbda_list, v_list)], axis=0) + generate_gaussian_orthogonal_tensor_ensemble(p, n)
    matrix = symmetric_unfold(tensor, q)[0] if symmetric_unfolding else tensor.reshape(n**q, n**(p-q))
    eigval = sp.linalg.eigvalsh(matrix) / (alpha * n**((p - 2) / 4))
    plt.figure()
    plt.plot(semicircle_list_hq, semicircle_curve, linestyle="--", color="black", linewidth=2, label="Theory")
    plt.hist(eigval, bins=100, range=(-2.5, 15), density=True, alpha=0.7, edgecolor="black", facecolor='tab:gray', label=f"n={n}")
    plt.legend()
    plt.ylim(0, 0.6)
    plt.show()
