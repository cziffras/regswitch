import numpy as np

from regswitch.references.hmm import HMM, CategoricalEmission

A = np.array([[0.5, 0.5], [0.4, 0.6]])
B = np.array([[0.5, 0.2], [0.4, 0.4], [0.1, 0.4]])
pi0 = np.array([0.2, 0.8])
hmm = HMM(["C", "H"], A, CategoricalEmission(B), pi0)


def test_viterbi_three_observations():
    log_prob, path = hmm.viterbi([2, 0, 2])
    assert list(path) == [1, 0, 1]
    assert abs(np.exp(log_prob) - 0.0128) < 1e-12


def test_viterbi_single_observation():
    log_prob, path = hmm.viterbi([2])
    assert list(path) == [1]
    assert abs(np.exp(log_prob) - 0.32) < 1e-12
