# E32 · Zero counts in the attainment argument for P42

**Status** · An explicit repair of the upper-bound argument, submitted for independent mathematical audit. The statement, experiment, proof history and evidence grades of P01–P47 are unchanged. This note does not certify the other steps of the theorem.

[Original §32 at the archived commit](https://github.com/Science-Frontier-Organization/SCPmath-Cost-Aware-Learning/blob/78bdc5183bbc2124665af1dd280719ae20d63dc2166d5cc587d00ac32cda5d24/experiments/frontier/docs/32_从付费观测到预测损失的局部极小极大界.md) · [Original note in this tree](../experiments/frontier/docs/32_从付费观测到预测损失的局部极小极大界.md) · [Earlier qualification in §38 V.3](../experiments/frontier/docs/38_严格性审查.md)

## The gap

The paragraph beginning “对各结点用本次购买的经验条件概率拟合” uses a safe value on an empty node and then asserts conditional centring. Given the information just before node $v$, write $N_v$ for its scheduled count and $s_v$ for a bounded safe probability vector. Even in the virtual design with no last-minute budget stop, the conditional error of the implemented frequency estimate is

$$
E_\theta[\widehat\theta_v-\theta_v\mid\mathcal F_{v-}]
  = 1_{\{N_v=0\}}(s_v-\theta_v).
$$

For example, an empty child with true success probability 0.8 and a safe value 0.5 has conditional error −0.3. The cross terms of the implemented estimator cannot be set identically to zero on this basis. Conditioning on the global event that all nodes are occupied can itself create selection bias.

## Scope and construction

Fix the finite tree, a sufficiently small closed parameter neighbourhood inside the product of open simplices and a **fixed positive design perturbation**. Use the rights, bounded positive edge tariffs, independent cases, non-replicable prefixes and smooth shared optimum in §32 as narrowed by §38. Work in a topological order. Sample the paid pilot on independent cases. First analyse the virtual process that carries out all planned purchases regardless of the last budget guard. For each node, choose the arriving cases in an order independent of their unseen next transitions. Never use outcomes at that node to determine its virtual count. The full-observation variant takes all arrivals after fixing the root counts.

Let $G$ be the event that the pilot transition errors are at most $\eta M^{-1/4}$ and stay in the chosen regular neighbourhood. With $\lfloor M^{2/3}\rfloor$ complete pilot paths per root, all reach probabilities have a common positive lower bound on this compact neighbourhood. A binomial lower-tail bound for arrivals followed by a conditional Hoeffding bound for each outgoing proportion and a finite union give

$$
\sup_\theta P_\theta(G^c)\le C\exp(-c M^{1/6}).
$$

Constants in this note may depend on the finite tree, neighbourhood and perturbation. On $G$, continuity and positivity of the perturbed plan give a constant $b>0$ such that all nominal counts exceed $bM$ for sufficiently large $M$. The paid pilot, reserve of order $M^{3/4}$ and bounded rounding are included in this assertion.

## Why empty or small counts are negligible

Let $p_*>0$ bound every allowed transition probability from below. Take a root lower fraction $b_0<b$ and recursively let $b_{j+1}=\min(b/2,p_* b_j/2)$. Given at least $b_j M$ virtual purchases at a depth-$j$ parent and the past just before they are revealed, each child's arrival count is marginally binomial with success probability at least $p_*$. The probability of fewer than $b_{j+1}M$ arrivals is bounded by $\exp(-p_* b_j M/8)$. Taking the smaller of arrivals and the nominal target preserves this lower bound outside the same failure event. The argument also applies when every arrival must be purchased. Induct on depth, integrating over each parent history. Siblings need not be independent. Thus for some $\kappa>0$,

$$
\sup_\theta P_\theta(G\cap\{\min_v N_v<\kappa M\})\le C e^{-c M}.
$$

This proves the required tail for the virtual plan. Convergence of the frequencies in probability on its own would not justify multiplying a rare loss by $M$.

## The centred comparison variable

Use the true probability **only in the proof** and put

$$
e_v^*=\frac{1_{\{N_v>0\}}}{N_v\vee1}
 \sum_{i=1}^{N_v}(Y_{vi}-\theta_v),
$$

where $Y_{vi}$ is a one-hot transition vector with the last coordinate omitted. No oracle value is returned by the algorithm. In the virtual filtration the count and the choice of arrivals are measurable before revealing that node. Conditional on this past, the transitions are independent draws from $\theta_v$. Consequently

$$
E[e_v^*\mid\mathcal F_{v-}]=0,\qquad
E[e_v^*e_v^{*\top}\mid\mathcal F_{v-}]
=\frac{1_{\{N_v>0\}}}{N_v\vee1}I_v^{-1}.
$$

For a preceding node $u$, $e_u^*$ is measurable at this point, so the virtual cross moment is zero by iterated expectation. These identities condition on the pilot and past only. They do not condition on future counts or successful completion. The implemented and comparison errors differ only on zero counts, by a bounded vector. Any bounded quadratic expectation therefore changes by at most $C(e^{-cM}+e^{-c M^{1/6}})$, uniformly. After multiplication by $M$ this tends to zero.

By independence and bounded fourth moments the conditional fourth moment at positive count $m$ is at most $C/m^2$. Split the expectation at $\kappa M$ and use the preceding tail bound to get $E\|e^*\|^4=O(M^{-2})$, including the negligible pilot failure event. This also holds for bounded frequency fallbacks. With $x_v=P_vt_v>0$, the original virtual frequency convergence $N_v/M\to x_v$ and the same split give

$$
M E_\theta[1_{\{N_v>0\}}/(N_v\vee1)] \longrightarrow 1/x_v.
$$

On the large-count part the integrand after scaling is bounded by $1/\kappa$. The other part contributes at most $M P(N_v<\kappa M)$. Uniform convergence follows for fixed perturbation from compactness, continuity of the unique perturbed plan, the pilot bound and finite-depth concentration. The plug-in optimum can be kept in the regular neighbourhood except on negligible events by the same concentration argument. The quadratic loss expansion uses the derivative in (97). The second-order remainder of the parameter map and the cubic loss remainder contribute $O(M^{-3/2})$ in expectation before scaling, by the fourth-moment bound. For the perturbed allocation the leading scaled risk is therefore $\tfrac12\sum_v P_v^2 V_v/x_v$.

## Returning to the actual budget

Given a good pilot, use nominal counts based on estimated reach probabilities and an explicit reserve $K M^{3/4}$ after paying for the pilot. With a fixed finite tree the expected unit prices differ from their pilot estimates by at most $C\eta M^{-1/4}$. Nominal spend computed at true expected prices differs from the planned spend by at most $C'\eta M^{3/4}+O(1)$. Shortages only reduce nominal counts. In the complete-path variant, apply the same bound to bounded whole-path prices or their conditional expectation given the pilot, since the root counts are fixed. Choose $K$ to dominate this error and the bounded final guard. Bounded martingale differences for realised charges over at most $O(M)$ virtual purchases give a remaining guard probability at most $C\exp(-c M^{1/2})$ on a good pilot. Positive charges make a premature guard imply virtual spend within the maximum single-purchase price of the cap or above it.

Couple actual and virtual executions until the guard fires. Compactness and bounded evaluation loss bound their scaled expected loss difference by $CM(e^{-cM^{1/2}}+e^{-cM^{1/6}})=o(1)$. This coupling uses no exact centring claim for the budget-stopped estimator. First take the budget limit, then shrink the neighbourhood and finally remove the positive perturbation, as in §38. Constants need not be uniform as the perturbation vanishes.

**Audit conclusion.** Under these hypotheses the zero-count correction leaves the first-order constant in (95) unchanged. The repair does not imply exact finite-sample unbiasedness. A growing tree, reach probabilities tending to zero, outcome-dependent selection at the same node or an unbounded fallback loss would require a separate argument.
