# Arbitrarily Many Efficiency Reversals under Hard Budgets

**Question.** As early stopping becomes more likely, must the risk relative to complete sampling cross one only once? Integer residual budgets can prevent monotonicity even for a two-stage law.

## Model

Each independent complete case costs the positive integer $L$. A paid prefix reveals whether event $A$ holds and, on that event, supplies a predictor $B$ of the full vector $G$. Put $U=1_A(G-B)$, let the integer saving $D$ lie in $[0,L-1]$ and be zero outside $A$. Independent $J\sim\mathrm{Bernoulli}(\epsilon)$ gives charge $X=L-JD$ and estimator

$$
Z=G+\frac{\epsilon-J}{1-\epsilon}U.
$$

The full centred quadratic risk $V$ is positive and both complete and residual second moments are finite in the chosen metric. For $M=nL+u$ with $0\le u<L$, keep the longest completed prefix. An incomplete final attempt contributes no observation. Define $\mathcal R_n$ as the stopped mean's MSE divided by $V/n$, and $r=E\|U\|_Q^2/V$.

## Claim and proof route

[P11 and its corollary](../experiments/frontier/docs/07_稀少截断与多次反转.md) take $\epsilon=\lambda/n$ for fixed nonnegative $\lambda$ and fixed remainder. For $P_\lambda$ Poisson with mean $\lambda$, and independent copies of the saving independent of $P_\lambda$,

$$
n(\mathcal R_n(\lambda/n)-1)\longrightarrow
r\lambda-E\left\lfloor\frac{u+\sum_{i=1}^{P_\lambda}D_i}{L}\right\rfloor .
$$

The sparse first $n$ draws release a compound-Poisson amount. The numerator penalty and the change in the random number of completions must be expanded together. Bounded savings and uniform moments control the additional attempts.

Take $L=3,u=1,D=1,r=1/3$ with independent centred increments of variances $2/3,1/3$. Filtering the residue classes modulo three gives

$$
\frac{2}{3\sqrt3}\exp(-3\lambda/2)\sin(\sqrt3\lambda/2).
$$

For any prescribed finite number of changes, choose finitely many increasing non-zero alternating-sign arguments. One sufficiently large **finite** $n$ then works at all these arguments. The finite-budget risk is continuous for $0<\epsilon<1$, yielding the asserted crossings arbitrarily near zero. There is no claim of infinitely many crossings at a single fixed finite budget.

## Evidence, overlap and boundaries

[rare.py](../experiments/frontier/rare.py), [renewal.py](../experiments/frontier/renewal.py), [the recorded enclosures](../experiments/frontier/results/rare_enclosures.csv) and [compound checks](../experiments/frontier/results/renewal/compound.csv) support review. The sign construction is an analytic argument. At $n=100000$ the recorded relative MSE reduction at $\lambda=5$ is about $1.41\times10^{-9}$. Many sign changes need not have practical magnitude.

[Glynn–Whitt, Glynn–Heidelberger and Liu–Wang](../experiments/frontier/docs/39_独立成文与优先权.md) are central prior-work checks. Separate the [fixed-law lattice expansion P12](../experiments/frontier/docs/08_费用相关与有限预测.md) from the sparse array above. A fixed-law remainder cannot simply be substituted into the latter. Priority for the joint limit and the construction remains open, as does the behaviour under alternative overshoot, quota and reuse conventions.
