"""
This is a pedagogical implementation of a working HMM that is mostly based on the support document (find it in
docs). The architecture is done to suggest what the JAX implementation will look like, the main HMM classes implement
the forward and the Viterbi algorithm, the Baum-Welch algorithm is wrapped in a `fit` method. This implementation is
to be supplemented by an optimized JAX version that we will be using to benchmark performance.

ALL METHODS HAVE EXHAUSTIVE DOCSTRINGS ON THEORY:
-------------------------------------------------

> This is completely on purpose, I myself prefer to have my documentation
    closer to the code in both spatial and syntactic meanings of the term.
> JAX implementations will have way less documentation, or at least "JAX focused"
    documentation, but roughly nothing on the theory itself.
"""

import numpy as np
from functools import cache
from typing import Protocol


class EmissionModel(Protocol):
    """Every emission model stores its parameters as a single flat vector theta,
    this way categorical and continuous emissions can be written the same way."""

    theta: np.ndarray  # (d,) flat parameter vector

    def log_likelihoods(self, seq_obs):
        """(T, N) matrix L[t, j] = b_j(o_t; theta_j)"""
        ...

    def fit_weighted(self, seq_obs, gammas): ...

    def sample(self, q):
        """Samples an observation given a current hiddent state."""
        ...


class CategoricalEmission:
    """Discrete emissions: B[v, j] = P(o = v | q = j), shape (M, N), columns sum to 1.
    theta = B.ravel(), of size M * N."""

    def __init__(self, B):
        B = np.asarray(B, dtype=float)
        self.shape = B.shape  # (M, N)
        self.theta = B.ravel()  # the only stored parameters

    @property
    def B(self):
        return self.theta.reshape(self.shape)  # structured view of theta, no copy

    def log_likelihoods(self, seq_obs):
        with np.errstate(
            divide="ignore"
        ):  # -inf is not a problem in viterbi we only consider argmax
            return np.log(self.B[np.asarray(seq_obs)])  # (T, N)

    def fit_weighted(self, seq_obs, gammas):  # gammas is (T, N)
        """Formula A.28 from reference document."""
        n_obs_labels = len(self.B)
        counts = (
            np.eye(n_obs_labels, dtype=int)[seq_obs].T @ gammas
        )  # (T, n_obs_labels = M).T @ (T, N) = (M, N)
        B_hat = counts / np.sum(gammas, axis=0)  # (M, N)
        return CategoricalEmission(B_hat)

    def sample(self, q, rng):
        u = rng.uniform()
        cdf = np.cumsum(self.B[:, q])  # cumulative distribution function
        cdf[-1] = 1
        # This is NOT the most efficient way to sample
        # from a categorical, but it is more intuitive
        # we could have written np.choice(M, self.B[:, q])
        return np.searchsorted(cdf, u)


class GaussianEmission:
    """Gaussian emission model. Does not support n-dimensional observations."""

    def __init__(self, mu, sigma):
        self.theta = np.concatenate([np.asarray(mu, float), np.asarray(sigma, float)])
        self.N = len(mu)

    @property
    def mu(self):
        return self.theta[: self.N]  # (N,)

    @property
    def sigma(self):
        return self.theta[self.N :]  # (N,)

    def log_likelihoods(self, seq_obs):
        x = np.asarray(seq_obs, float)[:, None]  # (T, 1)
        z = (x - self.mu[None, :]) / self.sigma[None, :]  # (T, N)
        log_b = -0.5 * z**2 - np.log(self.sigma * np.sqrt(2 * np.pi))
        return log_b

    def fit_weighted(self, seq_obs, gammas):
        x = np.asarray(seq_obs, float)[:, None]
        w = gammas / np.sum(gammas, axis=0)[:, None]  # (T, N)
        mus = (w * x).sum(axis=0)
        sigmas = np.sqrt((w * (seq_obs - mus) ** 2).sum(axis=0))
        return GaussianEmission(mus, np.maximum(sigmas, 1e-6))

    def sample(self, q, rng):
        return rng.normal(loc=self.mu[q], scale=self.sigma[q], size=1)


class HMM:
    def __init__(self, Q, A, emission, pi0):
        self.Q = Q
        self.A = A
        self.emission = emission  # with CategoricalEmission, B of shape (|O|, N)
        self.pi0 = pi0

    def _scaled_emission_likelihoods(self, seq_obs):
        """Row-rescaled emission likelihoods: returns L, with max_j L[t, j] = 1,
        and log_shift, such that b_j(o_t) = L[t, j] * exp(log_shift[t])."""
        log_b = self.emission.log_likelihoods(seq_obs)
        log_shift = log_b.max(axis=1)
        return np.exp(log_b - log_shift[:, None]), log_shift

    def log_likelihood(self, seq_obs):
        """
        Log-likelihood of an observation sequence, with the scaled forward algorithm.
        b_j(o_t) = L_tilde[t, j] * exp(m_t), so c_t = c_tilde_t * exp(m_t) and
        log P(O) = sum_t log c_tilde_t + sum_t m_t.

        Parameters
        ----------
        seq_obs : sequence, length T
            Observation sequence.

        Returns
        -------
        loglik : float
            log P(o_1, ..., o_T).
        alpha : np.ndarray, shape (N,)
            Filtering distribution P(q_T = j | o_1, ..., o_T) at the last step.

        Notes
        -----
        See `_forward` for the derivation.
        """
        L, log_shift = self._scaled_emission_likelihoods(
            seq_obs
        )  # (T, N), L[t, j] = b_j(o_t)
        logliks, alphas = self._forward(L)
        return logliks.sum() + log_shift.sum(), alphas[-1]

    def _forward(self, L):
        r"""
        Scaled forward algorithm (numerically stable for long sequences).

        Parameters
        ----------
        L : np.ndarray, shape (T, N)
            Emission likelihoods, L[t, j] = b_j(o_t).

        Returns
        -------
        log_cs : np.ndarray, shape (T,)
            log P(o_t | o_1, ..., o_{t-1}) for t = 1, ..., T; their sum is log P(o_1, ..., o_T).
        alphas : np.ndarray, shape (T, N)
            Filtering distribution P(q_t = j | o_1, ..., o_t) for all t ranging from 1 to T.

        Notes
        -----
        It is straightforward to see that:
            alpha_t = P(o_1, ..., o_t, q_t = j)
                    = P(o_t | q_t = j, o_{1:t-1}) * P(q_t = j, o_{1:t-1})
                    = P(o_t | q_t = j) * sum_i [ P(q_t = j, q_{t-1} = i, o_{1:t-1}) ]
                    = P(o_t | q_t = j) * sum_i [ P(q_t = j | q_{t-1} = i) * P(q_{t-1} = i, o_{1:t-1}) ]
                                                                            ^^^^^^^^^^^^^^^^^^^^^^^^^
                                                                                   alpha_{t-1}

        In shorter notations we get what follows (b(o_t) = (b_1(o_t), ..., b_N(o_t)) = L[t], the emission likelihoods):
            alpha_t(j)  = P(o_1, ..., o_t, q_t = j)              joint, sums to P(o_{1:t}) (< 1 in the discrete case,
                                                                 a density that may exceed 1 in the continuous case)
            alpha_1     = pi0 * b(o_1)
            alpha_t     = (alpha_{t-1} @ A) * b(o_t)             (* : element-wise)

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
        In the continuous case the b_j(o_t) are densities: c_t is a predictive density,
        log c_t may be positive, and the product may overflow as well as underflow;
        the scaling handles both, and the result is a log-density.

        The idea is merely to compute P(q_t | o_{1:t}) and log c_t that are added instead
        of multiplying probabilities that would, beyond a given t, collapse to 0 and give invalid
        results.

        References
        ----------
        Jurafsky & Martin, Speech and Language Processing, Appendix A, Fig. A.7.
        """
        T, N = L.shape
        alphas = np.empty((T, N))
        log_cs = np.empty(T)

        alpha = self.pi0 * L[0]
        c = alpha.sum()
        alphas[0], log_cs[0] = alpha / c, np.log(c)
        for t in range(1, T):
            alpha = (alphas[t - 1] @ self.A) * L[t]
            c = alpha.sum()
            alphas[t], log_cs[t] = alpha / c, np.log(c)

        return log_cs, alphas

    def viterbi(self, seq_obs):
        r"""
        Viterbi algorithm: most probable sequence of hidden states given the observations
        (maximum a posteriori decoding), without enumerating the N^T possible sequences.

        Parameters
        ----------
        seq_obs : sequence, length T
            Observation sequence.

        Returns
        -------
        log_prob : float
            log P(q^*_{1:T}, o_{1:T}) = log max_j nu_T(j), the log joint probability
            of the best path.
        hidden_seq : np.ndarray of int, shape (T,)
            q^*_{1:T}, the most probable sequence of hidden states.

        Notes
        -----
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

        Complexity: O(T . N^2) time for the recursion. This implementation keeps the N best
        paths explicitly instead of backpointers: copying them costs O(T^2 . N) time overall,
        and O(T . N) memory.

        References
        ----------
        Jurafsky & Martin, Speech and Language Processing, Appendix A, Fig. A.9.
        """

        N = len(self.Q)  # the number of states
        log_A = np.log(self.A)
        L = self.emission.log_likelihoods(seq_obs)  # (T, N), L[t, j] = b_j(o_t)

        # what is called initialization step in Figure A.9
        log_v = np.log(self.pi0) + L[0]
        paths = np.array([[j] for j in range(N)])  # (N, 1)

        # A[i, j] --> prob transition from i to j
        for l in L[1:]:
            a = log_v[:, None] + log_A
            best_i = a.argmax(axis=0)
            log_v = np.max(a, axis=0) + l
            paths = np.concatenate((paths[best_i], np.arange(N)[:, None]), axis=1)

        best_path_idx = log_v.argmax(axis=0)
        hidden_seq = paths[best_path_idx]
        return log_v.max(), hidden_seq

    def forward_backward(self, seq_obs):
        """
        Forward-backward algorithm: posterior probabilities of the hidden states (E-step of Baum-Welch).

        Parameters
        ----------
        seq_obs : sequence, length T
            Observation sequence.

        The method also uses the model's attributes:
            pi0 : (N,)    initial distribution
            A   : (N, N)  A[i, j] = P(q_{t+1} = j | q_t = i)
            L   : (T, N)  L[t, j] = b_j(o_t), emission likelihoods (computed by the emission model)

        Returns
        -------
        loglik : float
            log P(o_{1:T}).
        xis : np.ndarray, shape (T-1, N, N)
            xi[t, i, j] = P(q_t = i, q_{t+1} = j | o_{1:T}).
        gammas : np.ndarray, shape (T, N)
            gamma[t, j] = P(q_t = j | o_{1:T}).

        Notes
        -----
        Estimating the transition and observation matrices of an HMM might be difficult
        since, by definition, hidden states are hidden: they cannot be measured and used
        to estimate the HMM parameters with a maximum likelihood criterion. We thus introduce
        the Baum-Welch algorithm, which uses only observation data, hypothesizes a model and
        criticizes its implications.

        The backward probability: the probability to observe o_{t+1:T} knowing
        q_t = i and lambda = (A, B), an estimate. This one has not been computed yet:

        beta_t(i) = P(o_{t+1:T} | q_t = i, lambda = (A, B))
          = sum_j [ P(o_{t+1:T}, q_{t+1} = j | q_t = i) ]
          = sum_j [ P(o_{t+1} | o_{t+2:T}, q_{t+1} = j, q_t = i) . P(o_{t+2:T}, q_{t+1} = j | q_t = i) ]
          = sum_j [ P(o_{t+1} | q_{t+1} = j) . P(o_{t+2:T} | q_{t+1} = j, q_t = i) . P(q_{t+1} = j | q_t = i) ]
                    (output independence)
          = sum_j [ P(o_{t+1} | q_{t+1} = j) . P(o_{t+2:T} | q_{t+1} = j) . P(q_{t+1} = j | q_t = i) ]
                                                ^^^^^^^^^^^^^^^^^^^^^^^^^
                                                    beta_{t+1}(j)
             (Markov: given q_{t+1}, the future does not depend on q_t)
          = sum_j [ b_j(o_{t+1}) . beta_{t+1}(j) . a_ij ]
          = A @ (b(o_{t+1}) * beta_{t+1}) in vector form

        with beta_T(i) = 1 (no observation left after T).

        In his seminal tutorial, Rabiner introduces the following normalization for beta:
            During the forward pass we compute [c_1, ..., c_T], with c_t = P(o_t | o_{1:t-1}),
            Rabiner normalizes beta_t with prod_{s>t}(c_s) = P(o_{t+1:T} | o_{1:t}),
            which turns out to be really useful when computing the product of the forward
            and backward probabilities later on.

        The forward probability: the probability that q_t = i given o_{1:t}, already computed
        with our model when its parameters are set, in the `_forward` method.

        The core of the algorithm is to determine the transition probabilities, we name it:
            a_hat_{i, j} = (expected number of transitions from state i to j) / (expected number of transitions from i)

        Finding the numerator is the key, since it gives the denominator by summing over j. The numerator
        could be estimated if we knew, given the observations, the probability of transitioning from i to j
        at every time t: we could simply sum it over the time dimension to get an estimation of the numerator.
        Let xi be this probability:
            xi_t(i, j) = P(q_t=i, q_{t+1}=j | O, lambda)        (with O = o_{1:T})

                       = P(q_t=i, q_{t+1}=j, o_{1:T} | lambda) / P(O)
                       = P(q_{t+1}=j, o_{t+1:T} | q_t=i, o_{1:t}, lambda) * P(q_t=i, o_{1:t} | lambda) / P(O)
                       = P(q_{t+1}=j, o_{t+1:T} | q_t=i, lambda) * alpha_t(i) / P(O)
                               (given q_t, the future does not depend on o_{1:t})

                       = P(o_{t+1:T} | q_{t+1}=j, q_t=i, lambda) * P(q_{t+1}=j | q_t=i) * alpha_t(i) / P(O)
                       = P(o_{t+1} | q_{t+1}=j) * P(o_{t+2:T} | q_{t+1}=j) * a_ij * alpha_t(i) / P(O)
                               (output independence, then Markov: given q_{t+1}, o_{t+2:T} does not depend on q_t)

                       = alpha_t(i) * a_ij * b_j(o_{t+1}) * beta_{t+1}(j) / P(O)

        However, we normalized alpha (in the forward algorithm) and beta (see above), so we finally get:
            alpha_t(i)     = alpha_hat_t(i)     * c_1 ... c_t
            beta_{t+1}(j)  = beta_hat_{t+1}(j)  * c_{t+2} ... c_T
            P(O)           = c_1 ... c_T

           -----------------------------------------------------------------------------------
           | xi_t(i, j) = alpha_hat_t(i) * a_ij * b_j(o_{t+1}) * beta_hat_{t+1}(j) / c_{t+1} |
           -----------------------------------------------------------------------------------

        Estimating our numerator simply comes down to A.23 in the reference document.

        We must then update the emission's parameters: they might be simple weights, as in the case of a categorical
        emission, or density parameters in a continuous one; this is what motivates the `EmissionModel` Protocol and
        the `fit_weighted` method. Here we simply focus on the Baum-Welch part of this process.

        WITH CATEGORICAL EMISSIONS:
            The idea is to estimate the average number of times we observe each observation symbol from each hidden
            state; again, we cannot access them directly. If we could, we would filter out the times when q_t = j and
            then compute the ratio of the total number of observations vk when q_t = j over the total time spent in
            q_t = j. The variable of interest is the indicator 1_{q_t = j}, so we compute gamma such that:

                gamma_t(j) = E[1_{q_t = j} | O] (best estimation of the indicator)
                           = P(q_t = j | O, lambda)
                           = P(q_t = j, O | lambda) / P(O | lambda)
                           = P(o_{t+1:T} | q_t = j, o_{1:t}, lambda) * P(q_t = j, o_{1:t} | lambda) / P(O | lambda)
                           = beta_t(j) alpha_t(j) / P(O | lambda)
                           = beta_hat_t(j) * alpha_hat_t(j)

            The counts can be immediately retrieved by:
                b_hat_j(vk) = sum_t [ 1_{o_t == vk} (can be denoted as a dirac) gamma_t(j) ] / sum_t [ gamma_t(j) ] (A.28 in reference)

                > this quantity answers: what proportion of the time spent in state j produced the
                                         observation vk?

        WITH CONTINUOUS EMISSIONS:
            This case is slightly more difficult since no equality such as o_t == vk can hold; instead,
            each observation receives a weight w_t = gamma_t(j) / sum_t [ gamma_t(j) ], which gives us an
            empirical distribution P_hat:

                P_hat_j = sum_t [w_t delta_{o_t} (a point mass on o_t)]

            In the previous case, all that remained to do was to take P_hat_j({vk}), which would not
            give 0 since the dirac could be met exactly; it's no longer possible. Instead, when building the
            emission model, we choose a form for the law of observations (a Gaussian, a Weibull, a Student...),
            so we simply need to find its parameters such that they minimize the KL divergence with the empirical
            law, which gives:

                theta_hat_j = argmin_{theta} KL(P_hat || b(.; theta)) = argmax_{theta} sum_t [w_t log b(o_t; theta)]

            This is an optimization problem, solved in the `fit_weighted` method of the emission model.
            Some cases are simpler: in a Gaussian emission model, we simply have to compute the mean and variance
            of the empirical distribution to parametrize our density.

        References
        ----------
        Jurafsky & Martin, Speech and Language Processing, Appendix A, eq. A.15 to A.28.
        Rabiner (1989), A tutorial on hidden Markov models and selected applications in speech recognition.
        """
        T, N = len(seq_obs), len(self.Q)
        L, log_shift = self._scaled_emission_likelihoods(seq_obs)
        log_cs, alphas = self._forward(L)
        cs = np.exp(log_cs)

        betas = np.ones((T, N))
        for t in range(T - 2, -1, -1):
            betas[t] = self.A @ (L[t + 1] * betas[t + 1]) / cs[t + 1]

        # (T,) = [sum_i [alpha_1(i) * beta_1(i)], ..., sum_i [alpha_T(i), beta_T(i)]]
        # C = np.einsum("ij,ij->i", alphas, betas) --> this normalization constant is not right, see document + docstring

        C = cs[1:]  # [..., c_{t+1}, ...] with shape=(T-1,)
        xis = (
            # for those not familiar with einstein notations, read this as :
            #       out[t,i,j] = first[t,i] * second[i,j] * third[t,j] * fourth[t,j]
            np.einsum("ti,ij,tj,tj->tij", alphas[:-1], self.A, L[1:], betas[1:])
            / C[:, None, None]
        )  # (T-1, N, N)

        gammas = alphas * betas

        return np.sum(log_cs, axis=0) + log_shift.sum(), xis, gammas

    def fit(self, seq_obs, early_stopping=0.01, max_iter=1000):
        """
        Baum-Welch algorithm (EM): re-estimates pi0, A and the emission model from observations only
        for more details read the docstrings from `forward_backward`.

        Parameters
        ----------
        seq_obs : sequence, length T
            Observation sequence.
        early_stopping : float
            Stops when the log-likelihood increases by less than this value between two iterations.
        max_iter : int
            Maximum number of iterations.

        Returns
        -------
        model : HMM
            A new fitted model; /!\ the current instance is left unchanged.

        Notes
        -----
        See `forward_backward` for the derivation of xi, gamma and of the re-estimation formulas.
        """
        model = self
        prev_loglik, loglik = -np.inf, 0
        for _ in range(max_iter):
            loglik, xis, gammas = model.forward_backward(seq_obs)
            # A_hat is our estimation of the transition matrix !
            counts = np.einsum("tij->ij", xis)
            A_hat = np.einsum("ij,i->ij", counts, 1 / counts.sum(axis=1))
            updated_emission = model.emission.fit_weighted(
                gammas=gammas, seq_obs=seq_obs
            )
            model = HMM(Q=model.Q, A=A_hat, emission=updated_emission, pi0=gammas[0])
            if loglik - prev_loglik < early_stopping:
                break
            prev_loglik = loglik

        return model, loglik - prev_loglik < early_stopping

    def sample(self, n_samples, rng):
        """
        Ancestral sampling of hidden states and observations. This sampling method first
        uses the initial distribution and the transition matrix to generate hidden states
        that verify the model's assumptions (Markov dynamics) and then uses the sampled
        hidden states to generate observations with the emission model (mutual independence
        conditionally to q_t).

        Parameters
        ----------
        n_samples : int
            Length T of the sequence.
        rng : np.random.Generator
            Random generator, e.g. np.random.default_rng(seed), for reproducibility.

        Returns
        -------
        hidden_states : np.ndarray of int, shape (T,)
            q_{1:T}, drawn with q_1 ~ pi0 and q_{t+1} ~ A[q_t, :].
        observations : np.ndarray, shape (T,)
            o_{1:T}, drawn with o_t ~ b_{q_t}; the dtype is the one returned by the emission model.
        """
        N = len(self.pi0)
        hidden_states = np.empty(n_samples, dtype=int)
        observations = (
            []
        )  # a list since we do not know prior to sampling if observations are
        # continuous (float) or categorical (int)

        curr = rng.choice(N, p=self.pi0)
        for n in range(n_samples):
            if n > 0:
                curr = rng.choice(N, p=self.A[curr])
            hidden_states[n] = curr
            observations.append(self.emission.sample(q=curr, rng=rng))

        return hidden_states, np.array(observations)
