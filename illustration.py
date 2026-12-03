import numpy as np
import matplotlib.pyplot as plt
import math
import scipy as sp

from utils import create_symmetric_rank_one_tensor, generate_gaussian_orthogonal_tensor_ensemble


if __name__ == "__main__":

    np.random.seed(42)

    # Parameters
    p = 4
    n = 20

    # Constants
    q = p // 2
    qf = math.factorial(q)
    alpha = math.factorial(q) / math.factorial(p - 1)
    nu = (qf - 1) / qf
    overlaps_squared = False

    # Curve parameters
    tau_list = [0, 0.5, 1, 1.5, 2]

    v = np.zeros(n)
    for i in range(n//2 - n//5, n//2 + n//5):
        v[i] = 1
    v /= np.linalg.norm(v)

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    plt.set_cmap("coolwarm")
    axes[0].imshow(generate_gaussian_orthogonal_tensor_ensemble(p, n).reshape(n**q, n**q), vmin=-0.1, vmax=+0.1)
    axes[1].imshow(create_symmetric_rank_one_tensor(v, p).reshape(n**q, n**q), vmin=-0.01, vmax=+0.01)

    fig, axes = plt.subplots(2, 5, sharex=True, sharey=True)
    plt.set_cmap("coolwarm")
    for i, tau in enumerate(tau_list):
        tensor = tau * n**((p - 2) / 4) * create_symmetric_rank_one_tensor(v, p) + generate_gaussian_orthogonal_tensor_ensemble(p, n)
        axes[0, i].imshow(tensor.reshape(n**q, n**q), vmin=-0.1, vmax=+0.1)
        axes[0, i].set_title(f'{tau:.2f}')
        matrix = tensor.reshape(n**q, n**q)
        eigenvalues, eigenvectors = sp.linalg.eigh(matrix, subset_by_index=[n**q - 1, n**q - 1])
        lbda_hat, v_hat = eigenvalues[0], eigenvectors[:, 0]
        overlap = np.dot(v_hat, create_symmetric_rank_one_tensor(v, q).flatten()) ** 2
        axes[1, i].imshow(tau * n**((p - 2) / 4) * np.outer(v_hat, v_hat), vmin=-0.1, vmax=+0.1)
        axes[1, i].set_title(f'{np.sqrt(overlap):.2f}')
    plt.show()
