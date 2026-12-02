def backward_forward(pi0, A_hat, L, seq_obs):
    """Estimating the transition and observation matrices of a HMM might be difficult
    since by definition hidden states are hidden so they cannot be measured and used
    to estimate the HMM parameters with a maximum likelihood criterion. We thus introduce
    the Baum-Welch algorithm that uses only observation data, hypothesize a model and
    critisize its implications.

    The backward probability : the probability to observe o_{t+1:T} knowing
    q_t = i and lambda = (A, B) an estimate. If I hypothesize that my model is right
    I should technically find i that maximizes this probability

    The forward probability : the probability that q_t = i given o_{1:t}, already computed
    with our model when its parameters are set in the `log_likelihood` function.

    pi0 : (N,)    initial distribution
    A   : (N, N)  A[i, j] = P(q_{t+1} = j | q_t = i)
    L   : (T, N)  L[t, j] = b_j(o_t), emission likelihoods (discrete or continuous, this
        is the reason why we decided to write this method out of the DiscreteHMM / ContinuousHMM
        classes)

    Returns
    -------
    loglik : float          log P(o_{1:T})
    gamma  : (T, N)         gamma[t, j]   = P(q_t = j | o_{1:T})
    xi     : (T-1, N, N)    xi[t, i, j]   = P(q_t = i, q_{t+1} = j | o_{1:T})
    """

    pass
