from hmm import DiscreteHMM
import numpy as np

A = np.array([[0.5, 0.5], [0.4, 0.6]])
B = np.array([[0.5, 0.2], [0.4, 0.4], [0.1, 0.4]])
pi0 = np.array([0.2, 0.8])
hmm = DiscreteHMM(["C", "H"], A, B, pi0)

log_prob, path = hmm.viterbi([2, 0, 2])
assert list(path) == [1, 0, 1]
assert abs(np.exp(log_prob) - 0.0128) < 1e-12

log_prob, path = hmm.viterbi([2])
assert list(path) == [1]
assert abs(np.exp(log_prob) - 0.32) < 1e-12
