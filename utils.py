from itertools import combinations_with_replacement, permutations
import math
import numpy as np


def generate_gaussian_orthogonal_tensor_ensemble(p, n):
    tensor = np.random.randn(*([n] * p))
    tensor_sym = np.zeros_like(tensor)
    for perm in permutations(range(p)):
        tensor_sym += np.transpose(tensor, axes=perm)
    return tensor_sym * (1 / math.factorial(p)) * np.sqrt(p / n)


def generate_symmetric_iid_gaussian_tensor(p, n):
    tensor = np.empty((n,) * p, dtype=float)
    for idx in combinations_with_replacement(range(n), p):
        value = np.random.randn()
        for perm in set(__import__('itertools').permutations(idx)):
            tensor[perm] = value
    return tensor


def create_symmetric_rank_one_tensor(v, p):
    result = v
    for _ in range(p - 1):
        result = np.kron(result, v)
    return result.reshape((len(v),) * p)


def _symmetric_indices_and_weights(n, q):
    if q == 0:
        return np.empty((1, 0), dtype=np.int64), np.ones(1, dtype=np.int64)

    indices = np.array(
        list(combinations_with_replacement(range(n), q)),
        dtype=np.int64,
    )

    q_fact = math.factorial(q)
    weights = np.empty(len(indices), dtype=np.int64)

    for k, alpha in enumerate(indices):
        _, counts = np.unique(alpha, return_counts=True)

        denominator = 1
        for c in counts:
            denominator *= math.factorial(int(c))

        weights[k] = q_fact // denominator

    return indices, weights


def symmetric_unfold(T, q):
    T = np.asarray(T)

    p = T.ndim

    if p < 1:
        raise ValueError("Tensor order must be at least 1.")

    if not 0 <= q <= p:
        raise ValueError("q must satisfy 0 <= q <= p.")

    if len(set(T.shape)) != 1:
        raise ValueError("T must have shape (n, ..., n).")

    n = T.shape[0]

    rows, row_weights = _symmetric_indices_and_weights(n, q)
    cols, col_weights = _symmetric_indices_and_weights(n, p - q)

    if q == 0:
        alpha = cols

        values = T[
            tuple(alpha[:, k] for k in range(p))
        ]

        return (
            values * np.sqrt(col_weights),
            rows,
            cols,
            row_weights,
            col_weights,
        )

    if q == p:
        alpha = rows

        values = T[
            tuple(alpha[:, k] for k in range(p))
        ]

        return (
            values * np.sqrt(row_weights),
            rows,
            cols,
            row_weights,
            col_weights,
        )

    multi = np.concatenate(
        [
            np.broadcast_to(
                rows[:, None, :],
                (len(rows), len(cols), q),
            ),
            np.broadcast_to(
                cols[None, :, :],
                (len(rows), len(cols), p - q),
            ),
        ],
        axis=2,
    )

    values = T[
        tuple(multi[..., k] for k in range(p))
    ]

    M = values * np.sqrt(
        row_weights[:, None] * col_weights[None, :]
    )

    return (
        M,
        rows,
        cols,
        row_weights,
        col_weights,
    )


def symmetric_unfold_inverse(M, n, p, q):
    if not 0 <= q <= p:
        raise ValueError("q must satisfy 0 <= q <= p.")

    rows, row_weights = _symmetric_indices_and_weights(n, q)
    cols, col_weights = _symmetric_indices_and_weights(n, p - q)

    if q == 0:
        M = np.asarray(M)

        if M.shape != (len(cols),):
            raise ValueError(
                f"M has shape {M.shape}, expected {(len(cols),)}."
            )

        values = M / np.sqrt(col_weights)

        T = np.empty((n,) * p, dtype=M.dtype)

        for c, beta in enumerate(cols):
            value = values[c]

            for perm in set(permutations(tuple(beta))):
                T[perm] = value

        return T

    if q == p:
        M = np.asarray(M)

        if M.shape != (len(rows),):
            raise ValueError(
                f"M has shape {M.shape}, expected {(len(rows),)}."
            )

        values = M / np.sqrt(row_weights)

        T = np.empty((n,) * p, dtype=M.dtype)

        for r, alpha in enumerate(rows):
            value = values[r]

            for perm in set(permutations(tuple(alpha))):
                T[perm] = value

        return T

    M = np.asarray(M)

    expected_shape = (len(rows), len(cols))

    if M.shape != expected_shape:
        raise ValueError(
            f"M has shape {M.shape}, expected {expected_shape}."
        )

    values = M / np.sqrt(
        row_weights[:, None] * col_weights[None, :]
    )

    T = np.empty((n,) * p, dtype=M.dtype)

    for r, alpha in enumerate(rows):
        for c, beta in enumerate(cols):
            value = values[r, c]
            multi = tuple(alpha) + tuple(beta)

            for perm in set(permutations(multi)):
                T[perm] = value

    return T
