import numpy as np
from functools import cache
from typing import Protocol

"""This is a pedagogical implementation of a working HMM
that is mostly based on the support document (find it in 
docs). The architecture is done to suggest what the JAX 
implementation will look like, the main HMM classes implement 
the forward and the viterbi algorithm, the rest can be found 
in baumwelch.py.
"""


def EmissionModel(Protocol):
    """The emission model is the main difference between a ContinuousHMM and a DiscreteHMM,
    it allows to compute"""

    def likelihoods(self, seq_obs):
        """(T, N) matrix L[t, j] = b_j(o_t)"""

    def fit_weighted(self, seq_obs, gamma):
        "d"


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

        It is straghtforward to see that:
            alpha_t = P(o_1, ..., o_t, q_t = j)
                    = P(o_t | q_t, o_{1:t-1}) * P(q_t, o_{1:t-1})
                    = P(o_t | q_t) * sum_i [ P(q_t, q_{t-1} = i, o_{1:t-1}) ]
                    = P(o_t | q_t) * sum_i [ P(q_t | q_{t-1} = i) * P(q_{t-1}, o_{1:t-1}) ]
                                                                    ^^^^^^^^^^^^^^^^^^^^^
                                                                        alpha_{t-1}

        In shorter notations we get what follows (observations are 0-indexed symbols, rows of B):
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

        The idea is merely to compute P(q_t | o_{1:t}) and log c_t that are added insteado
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

    def viterbi(self, seq_obs):
        r"""
        Viterbi algorithm: most probable sequence of hidden states given the observations
        (maximum a posteriori decoding), without enumerating the N^T possible sequences.

        Since P(o_{1:T}) does not depend on the states,
            argmax_{q_{1:T}} P(q_{1:T} | o_{1:T}) = argmax_{q_{1:T}} P(q_{1:T}, o_{1:T}),
        so we maximise the joint probability.

        By the chain rule:
            P(q_{1:T}, o_{1:T}) = P(o_T | q_{1:T}, o_{1:T-1}) . P(q_T | q_{1:T-1}, o_{1:T-1}) . P(q_{1:T-1}, o_{1:T-1})

        Using the Markov assumption on (q_t) and the output independence:
            P(q_{1:T}, o_{1:T}) = b_{q_T}(o_T) . a_{q_{T-1} q_T} . P(q_{1:T-1}, o_{1:T-1})

        Writing z_t(q_{1:t}) = P(q_{1:t}, o_{1:t}), this is a recursion along a path:
            z_t(q_{1:t}) = b_{q_t}(o_t) . a_{q_{t-1} q_t} . z_{t-1}(q_{1:t-1})

        Let nu_t(j) be the probability of **the best path ending in state j at time t**:
            nu_t(j) = max_{q_{1:t-1}} P(q_{1:t-1}, q_t = j, o_{1:t})

        Only z_{t} depends on q_{1:t-1}, and all factors are non-negative, so the max
        splits into a max over the previous state (Bellman's principle of optimality):
            nu_1(j) = pi_j . b_j(o_1)
            nu_t(j) = max_i (nu_{t-1}(i) . a_ij) . b_j(o_t)

        At each step we also store the best predecessor (deterministic, no sampling):
            bt_t(j) = argmax_i nu_{t-1}(i) . a_ij
        (b_j(o_t) does not depend on i, so it does not change the argmax; it is still
        needed in nu_t, which must remain a probability.)

        Backtracking:
            q_T^* = argmax_j nu_T(j),     q_{t-1}^* = bt_t(q_t^*)   for t = T, ..., 2

        Computations are done in log space (log is increasing, so it commutes with max):
            log nu_t(j) = max_i [log nu_{t-1}(i) + log a_ij] + log b_j(o_t)

        Complexity: O(T . N^2) time, O(T . N) memory for the backpointers.

        Returns
        -------
        log_prob : float
            log P(q^*_{1:T}, o_{1:T}) = log max_j nu_T(j), the log joint probability
            of the best path.
        hidden_seq : np.ndarray of int, shape (T,)
            q^*_{1:T}, the most probable sequence of hidden states.
        """

        N = len(self.Q)  # the number of states
        log_A = np.log(self.A)

        # what is called initialization step in Figure A.9
        log_v = np.log(self.pi0 * self.B[seq_obs[0]])
        paths = np.array([[j] for j in range(N)])  # (N, 1)

        # A[i, j] --> prob transition from i to j
        for o in seq_obs[1:]:
            a = log_v[:, None] + log_A
            best_i = a.argmax(axis=0)
            log_v = np.max(a, axis=0) + np.log(self.B[o])
            paths = np.concatenate((paths[best_i], np.arange(N)[:, None]), axis=1)

        best_path_idx = log_v.argmax(axis=0)
        hidden_seq = paths[best_path_idx]
        return log_v.max(), hidden_seq
