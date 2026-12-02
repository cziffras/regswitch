import numpy as np
from functools import cache


class DiscreteHMM:
    def __init__(self, Q, A, B, pi0):
        self.Q = Q
        self.A = A
        self.B = B  # finite number of possible states AND observations shape = (|O|, N)
        self.pi0 = pi0

    def log_likelihood_naive(self, seq_obs):
        """
        this function computes the likelihood of
        and observation sequence given an HMM, we only
        dispose of the generating model not the hidden states
        themselves, we denote lambda = (A, B). For each observation
        o_i there is a corresponding hidden state q_i with i in 1 ..T
        q_i has a markovian dynamics

        This implementation is a "naive" version that is the litteral
        Figure A.7 of the reference document.
        """

        @cache
        def alpha(t, j):
            if t == 0:
                return self.pi0[j] * self.B[seq_obs[0], j]
            return sum(
                [
                    alpha(t - 1, q) * self.A[q, j] * self.B[seq_obs[t], j]
                    for q in range(len(self.Q))
                ]
            )

        termination = sum([alpha(len(seq_obs) - 1, q) for q in range(len(self.Q))])
        return np.log(termination)

    def log_likelihood(self, seq_obs):
        r"""
        Log-likelihood of an observation sequence, computed with the scaled
        forward algorithm (numerically stable for long sequences).

        Notation (observations are 0-indexed symbols, rows of B):
            alpha_t(j)  = P(o_1, ..., o_t, q_t = j)              joint, sums to P(o_{1:t}) < 1
            alpha_1     = pi0 * B[o_1]
            alpha_t     = (alpha_{t-1} @ A) * B[o_t]             (* : element-wise)

        Scaling: at each step the vector is divided by its sum
            c_t         = sum_j alpha_t(j)  (computed on the scaled recursion)
                        = P(o_t | o_1, ..., o_{t-1})             predictive probability of o_t
            alpha_hat_t = alpha_t / c_t
                        = P(q_t = j | o_1, ..., o_t)             filtering distribution, sums to 1

        Since the update is linear in alpha, dividing at each step only rescales
        the result; the factors c_t are kept, and their product telescopes:
            prod_t c_t        = P(o_1, ..., o_T)
            sum_t  log(c_t)   = log P(o_1, ..., o_T)

        Without scaling, P(o_1, ..., o_T) decays geometrically with T and
        underflows to 0.0 in float64 after a few hundred steps; the sum of logs
        stays finite.

        The idea is merely to compute P(q_t | o_{1:t}) and log c_t that are added instead
        of multiplying probabilities that would up to a given t collapse to 0 and give invalid
        results.

        Returns
        -------
        loglik : float
            log P(o_1, ..., o_T).
        alpha : np.ndarray, shape (N,)
            Filtering distribution P(q_T = j | o_1, ..., o_T) at the last step.
        """
        alpha = self.pi0 * self.B[seq_obs[0]]
        c = alpha.sum()
        alpha /= c
        loglik = np.log(c)
        for o in seq_obs[1:]:
            alpha = (alpha @ self.A) * self.B[o]
            c = alpha.sum()
            alpha /= c
            loglik += np.log(c)
        return loglik, alpha
