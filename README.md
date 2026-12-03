# REGSWITCH : Understanding regime switching

> A pedagogical walk from hidden Markov models to particle filters,
> with every algorithm derived in its docstrings and tested against an exact oracle.

As I am currently working (December 2026) on several projects in which I am brought to model
regime switching in time series, I naturally got interested in Bayesian filters, hidden Markov
models, and most of all in
[this paper](https://www.cs.ubc.ca/~arnaud/doucet_gordon_vikram_particlejmls.pdf)
by Doucet, Gordon & Krishnamurthy (2001), which contains lots of different ideas, all being
extremely relevant for tackling several statistical topics at the same time.

This repo is entirely pedagogical; we shall also explore some optimizations with **JAX**.

## Roadmap

- **Hidden Markov models**, with both discrete and continuous observations ([reference document for HMMs](https://karczmarczuk.users.greyc.fr/TEACH/TAL/Doc/jurafsky_martin.pdf)) :
  - [x] Forward algorithm (scaled, numerically stable)
  - [x] Viterbi decoding
  - [x] Forward-backward (smoothing)
  - [x] Baum-Welch (EM learning)
  - [ ] KMeans initialization (BIC/AIC)
- **Kalman filters**
  - [ ] Linear Gaussian filter and likelihood
- **Bootstrap particle filters**
  - [ ] Filtering and unbiased likelihood estimation
- **Rao-Blackwellised particle filter (RBPF)** for jump Markov linear systems,
  following Doucet, Gordon & Krishnamurthy (2001)
  - [ ] Bootstrap proposal
  - [ ] Optimal proposal

Everything implemented here shall also have its **JAX** counterpart, all methods will also be heavily documented
