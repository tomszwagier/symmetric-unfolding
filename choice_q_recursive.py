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
    q_list = range(1, math.floor(p/2) + 1)
    n = 100
    n_exp, n_points = 10, 20
    tau_list = np.linspace(0, 1.5, n_points)
    tau_list_hq = np.linspace(0, 1.5, 1000)
    symmetric_unfolding = True

    # Generate a spike
    v = np.random.randn(n)
    v /= np.linalg.norm(v)
    overlap_curve = np.zeros((n_exp, n_points, len(q_list)))

    for i in range(n_exp):

        # Generate a symmetric Gaussian noise tensor
        noise_tensor = generate_gaussian_orthogonal_tensor_ensemble(p, n)

        for j, tau in enumerate(tau_list):
            print(tau)
            tensor = tau * n**((p - 2) / 4) * create_symmetric_rank_one_tensor(v, p) + noise_tensor

            for k, q in enumerate(q_list):
                # Constants
                dim = binom(q + n - 1, q) if symmetric_unfolding else n**q
                v_true = symmetric_unfold(create_symmetric_rank_one_tensor(v, q), q)[0] if symmetric_unfolding else create_symmetric_rank_one_tensor(v, q).flatten()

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
                overlap = np.abs(np.dot(v_hat, v))
                overlap_curve[i, j, k] = overlap

    plt.figure(figsize=(9, 3))
    for k, (q, color) in enumerate(zip(q_list, ["tab:blue", "tab:red"])):
        alpha = (math.factorial(q) * math.factorial(p - q)) ** (1 / 4) / (math.factorial(p - 1)) ** (1 / 2) if p >= 2 * q else math.sqrt(math.factorial(q) / math.factorial(p - 1))
        if q == 1:
            if p == 2 * q:
                plt.plot(tau_list_hq, [(0 if (tau / alpha) <= 1 else np.sqrt(1 - 1 / (tau / alpha)**2)**(1/q)) for tau in tau_list_hq], linestyle="--", color=color, label="Theory")
            elif p > 2 * q:
                plt.plot(tau_list_hq, [(0 if (tau / alpha) <= 1 else np.sqrt(1 - 1 / (tau / alpha)**4)**(1/q)) for tau in tau_list_hq], linestyle="--", color=color, label="Theory")
        else:
            if p == 2 * q:
                plt.plot(tau_list_hq, [(0 if (tau / alpha) <= 1 else 1) for tau in tau_list_hq], linestyle="--", color=color, label="Theory")
            elif p > 2 * q:
                plt.plot(tau_list_hq, [(0 if (tau / alpha) <= 1 else 1) for tau in tau_list_hq], linestyle="--", color=color, label="Theory")
        plt.plot(tau_list, np.mean(overlap_curve[:, :, k], axis=0), linestyle="-", color=color, label=f"n={n}")
        plt.fill_between(tau_list, np.mean(overlap_curve[:, :, k], axis=0) - np.std(overlap_curve[:, :, k], axis=0), np.mean(overlap_curve[:, :, k], axis=0) + np.std(overlap_curve[:, :, k], axis=0), color=color, alpha=.3)
    plt.legend()
    plt.show()
