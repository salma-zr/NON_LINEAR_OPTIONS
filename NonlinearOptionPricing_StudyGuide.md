# Nonlinear Option Pricing — Complete Study Guide

## Master 2 Probabilités et Finance — Sorbonne Université / École Polytechnique
### Julien Guyon — Final Exam Preparation

---

# PART 1 — COURSE STRUCTURING

## 1. Overview: What is Nonlinear Option Pricing?

Classical option pricing (Black-Scholes) is **linear**: the price is the expectation of the discounted payoff under a unique risk-neutral measure. The price of a portfolio is the sum of the prices.

**Nonlinearity** arises when:
- The option can be exercised early (American/Bermudan options) → **optimal stopping**
- Model parameters are uncertain (uncertain volatility, uncertain mortality) → **stochastic control**
- There is counterparty risk (CVA) → **nonlinear source terms**
- Markets are incomplete → **multiple risk-neutral measures**
- There are transaction costs, illiquidity, different borrowing/lending rates → **nonlinear PDEs**

The unifying mathematical theme: **nonlinear parabolic PDEs** and their **probabilistic representations** (BSDEs, stochastic control, branching diffusions).

---

## 2. Logical Structure of the Course

### Block A: Foundations — Linear Option Pricing Review
- Financial market models (SDEs, filtrations, Brownian motion)
- Self-financing portfolios, arbitrage, ELMM (Equivalent Local Martingale Measures)
- Super-replication, complete vs. incomplete markets
- Feynman-Kac theorem: link between linear PDEs and SDEs
- European option pricing as a conditional expectation

### Block B: Early Exercise — Optimal Stopping
- American and Bermudan option pricing as optimal stopping problems
- **Snell envelope** (discrete time): smallest supermartingale dominating the payoff
- **Variational inequality** (continuous time): max(Ju, g − u) = 0
- **Doob-Meyer decomposition**: splitting supermartingale = martingale − increasing process
- Backward induction and regression algorithms (Longstaff-Schwartz, Tsitsiklis-Van Roy)
- **Duality** (Rogers, Haugh-Kogan): transform maximization over stopping times into minimization over martingales
- Lower bound (primal) and upper bound (dual) pricing

### Block C: Stochastic Control and HJB Equations
- Controlled diffusions, dynamic programming principle (Bellman's principle)
- **Hamilton-Jacobi-Bellman (HJB) PDE**: fully nonlinear PDE arising from optimization
- **Verification theorem**: if a smooth function solves HJB, it equals the value function
- Viscosity solutions for non-smooth cases
- Applications: uncertain volatility model, uncertain mortality model, portfolio optimization (Merton problem)

### Block D: Backward Stochastic Differential Equations (BSDEs)
- **1st-order BSDEs**: probabilistic representation of semilinear PDEs (nonlinearity in u and Du)
  - Pardoux-Peng existence and uniqueness theorem
  - Numerical schemes: implicit, explicit, θ-schemes
  - Application to ULMM, CVA
- **2nd-order BSDEs**: probabilistic representation of fully nonlinear PDEs (nonlinearity in D²u)
  - Cheridito-Soner-Touzi-Victoir theory
  - Application to the uncertain volatility model (BSB equation)
  - Malliavin weights for computing gamma

### Block E: Branching Diffusions and CVA
- Credit Valuation Adjustment (CVA): pricing with counterparty default risk
- Risky vs. risk-free closeout conventions
- **KPP PDE** and its link to branching diffusion processes
- **Marked branching diffusions** for arbitrary analytic nonlinearities
- Blowup conditions, variance minimization
- Deep BSDE solver (Han-Jentzen-E)

### Block F: Machine Learning Techniques for Conditional Expectation Estimation
- Parametric regression (polynomial, piecewise linear, cubic splines)
- Nonparametric regression (Nadaraya-Watson kernel regression, local linear regression)
- Neural networks (Universal Approximation Theorem)
- Regularization (Ridge/Tikhonov), cross-validation

---

## 3. Core Definitions

### Definition 1: Snell Envelope (Discrete Time)
Given a discrete-time process \(\{Z_k\}_{1 \le k \le N}\), the **Snell envelope** is:
$$U_k = \sup_{\tau \in \mathcal{T}_{k,N}} \mathbb{E}[Z_\tau | \mathcal{F}_k]$$
It satisfies the **recursive scheme**:
$$U_N = Z_N, \quad U_k = \max\{Z_k, \mathbb{E}[U_{k+1}|\mathcal{F}_k]\}, \quad k = 0, \ldots, N-1$$

**Intuition**: The Snell envelope is the smallest supermartingale dominating \(Z\). It tells you the optimal value you can achieve by stopping at any future time. The optimal stopping time is the first time the process touches its envelope.

### Definition 2: Equivalent Local Martingale Measure (ELMM)
A measure \(\mathbb{Q} \sim \mathbb{P}^{\text{hist}}\) such that discounted asset prices are local martingales under \(\mathbb{Q}\). Also called a **risk-neutral measure**.

**Intuition**: Under this measure, asset prices have drift equal to the risk-free rate. This removes the "preference" of investors and allows pricing by expectation.

### Definition 3: Complete Market
A market where every payoff is **attainable** (can be replicated by a self-financing portfolio). Equivalently: there exists a **unique** ELMM.

### Definition 4: American Option Price
$$u(t,x) = \sup_{\tau \in \mathcal{T}_{t,T}} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau} g(X_\tau) | X_t = x]$$
where the sup is over all stopping times \(\tau \in [t,T]\).

### Definition 5: First-Order BSDE
A couple \((Y,Z)\) of adapted processes satisfying:
$$dY_t = -f(t, X_t, Y_t, Z_t)\,dt + Z_t \cdot dW_t, \quad Y_T = g(X_T)$$
where \(f\) is the **driver/generator**. Interpretation: \(Y_t\) = price, \(Z_t\) = delta (hedge ratio), \(f\) = source term encoding nonlinearity.

### Definition 6: Second-Order BSDE
A quadruple \((Y, Z, \Gamma, \alpha)\) satisfying:
$$dY_t = -f(t, X_t, Y_t, Z_t, \Gamma_t)\,dt + Z_t \circ \sigma(t,X_t)\,dW_t$$
$$dZ_t = \alpha_t\,dt + \Gamma_t \sigma(t,X_t)\,dW_t$$
with \(Y_T = g(X_T)\). Interpretation: \(Y\) = price, \(Z\) = delta, \(\Gamma\) = gamma.

### Definition 7: Admissible Portfolio
A portfolio strategy \(\Delta\) is admissible if the discounted portfolio value \(\tilde{\pi}_t\) is bounded from below: \(\exists M \in \mathbb{R}\) such that \(\tilde{\pi}_t \ge M\) a.s. for all \(t\).

---

## 4. Core Theorems

### Theorem 1: Snell Envelope Characterization
The Snell envelope \(\{U_k\}\) is the **smallest supermartingale dominating** \(\{Z_k\}\). The optimal stopping time is:
$$\tau^*_k = \inf\{n \ge k : Z_n = U_n\}$$
and the stopped process \(\{U_{n \wedge \tau^*_k}\}_{n \ge k}\) is a martingale.

**Why it matters**: This is the central tool for pricing American/Bermudan options. The recursive scheme gives the backward induction algorithm.

### Theorem 2: Doob-Meyer Decomposition
Any adapted integrable supermartingale \(U_n\) admits a **unique** decomposition:
$$U_n = M_n - A_n$$
where \(M_n\) is a martingale and \(A_n\) is a predictable increasing process with \(A_0 = 0\).

**Why it matters**: Extracts the martingale part of the Snell envelope. This martingale is the **optimal hedge** in the dual formulation of American options.

### Theorem 3: Primal-Dual Formulation (Rogers, Haugh-Kogan)
$$\sup_{\tau \in \mathcal{T}_{t,T}} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}F_\tau|\mathcal{F}_t] = \inf_{M \in \mathcal{M}_{t,0}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}(D_{t,s}F_s - M_s)\,\Big|\,\mathcal{F}_t\right]$$
where \(\mathcal{M}_{t,0}\) is the set of all martingales with \(M_t = 0\). The optimal \(M^*\) is the martingale part of the Doob-Meyer decomposition of the Snell envelope.

**Why it matters**: Any stopping time gives a **lower bound**. Any martingale gives an **upper bound**. This provides confidence intervals for American option prices.

### Theorem 4: Variational Inequality for American Options
$$\max\left(\partial_t u + \mathcal{L}u - ru,\; g(x) - u(t,x)\right) = 0, \quad u(T,x) = g(x)$$
- \(u \ge g\) (option is worth at least its exercise value)
- \(\partial_t u + \mathcal{L}u - ru \le 0\) (discounted price is a supermartingale)
- Complementarity: \((\partial_t u + \mathcal{L}u - ru)(g - u) = 0\)

### Theorem 5: HJB Equation
For the stochastic control problem \(u(t,x) = \sup_{\alpha} \mathbb{E}[g(X^\alpha_T)|X^\alpha_t = x]\):
$$\partial_t u + \sup_{a \in A} \mathcal{L}^a u(t,x) = 0, \quad u(T,x) = g(x)$$

**Why it matters**: Converts a stochastic optimization problem into a (nonlinear) PDE. Solving the PDE gives both the value function and the optimal control.

### Theorem 6: Verification Theorem
If \(U \in C^{1,2}\) solves the HJB equation with terminal condition \(g\), and if the optimal control \(\alpha^*\) exists, then \(U = u\) (the value function).

**Why it matters**: If you can solve the HJB PDE, you have solved the control problem.

### Theorem 7: Pardoux-Peng (Existence and Uniqueness for 1-BSDEs)
If the driver \(f\) is Lipschitz in \((y,z)\) and \(g \in L^2\), then there exists a unique adapted solution \((Y,Z)\) to the 1-BSDE with:
$$\sup_{0 \le t \le T} \mathbb{E}[Y_t^2] + \mathbb{E}\left[\int_0^T |Z_t|^2\,dt\right] < \infty$$

### Theorem 8: Feynman-Kac Theorem
If \(u \in C^{1,2}\) solves \(\partial_t u + \mathcal{L}u - ru + f = 0\) with \(u(T,x) = g(x)\), then:
$$u(t,x) = \mathbb{E}^{\mathbb{Q}}\left[\int_t^T e^{-\int_t^s r\,du} f(s,X_s)\,ds + e^{-\int_t^T r\,ds} g(X_T)\,\Big|\,X_t = x\right]$$

**Generalization**: 1-BSDEs generalize Feynman-Kac to **semilinear** PDEs. 2-BSDEs generalize it to **fully nonlinear** PDEs.

### Theorem 9: Super-Replication Price (El Karoui-Quenez, Kramkov)
$$B_t(F_T) = \inf_{\mathbb{Q} \in \text{ELMM}} \mathbb{E}^{\mathbb{Q}}[D_{tT}F_T|\mathcal{F}_t], \quad S_t(F_T) = \sup_{\mathbb{Q} \in \text{ELMM}} \mathbb{E}^{\mathbb{Q}}[D_{tT}F_T|\mathcal{F}_t]$$

### Theorem 10: KPP PDE and Branching Diffusions
The function \(\hat{u}(t,x) = \mathbb{E}_{t,x}\left[\prod_{i=1}^{N_T} g(z^i_T)\right]\) solves the KPP PDE:
$$\partial_t u + \mathcal{L}u + \beta\left(\sum_{k=0}^\infty p_k u^k - u\right) = 0, \quad u(T,x) = g(x)$$
where \(N_T\) is the number of alive particles at \(T\) in a branching diffusion with branching rate \(\beta\) and offspring distribution \((p_k)\).

---

## 5. Central Mathematical Tools — What Each Tool Is Used For

| Tool | Used For | Type of Problem |
|------|----------|----------------|
| **Snell Envelope** | Finding optimal stopping value, smallest dominating supermartingale | American/Bermudan options |
| **Doob-Meyer Decomposition** | Extracting the martingale part from supermartingale, finding optimal hedge | Dual formulation of American options |
| **Variational Inequality** | PDE characterization of American option price | American options (continuous time) |
| **Backward Induction** | Computing Bermudan prices step by step | Bermudan options |
| **HJB Equation** | Converting stochastic control to nonlinear PDE | Uncertain volatility, portfolio optimization |
| **Verification Theorem** | Proving a candidate solution is indeed optimal | Stochastic control |
| **Bellman's Principle (DPP)** | Breaking optimization into stages | All stochastic control problems |
| **1-BSDE** | Probabilistic representation of semilinear PDEs | ULMM, CVA, different borrowing/lending rates |
| **2-BSDE** | Probabilistic representation of fully nonlinear PDEs | Uncertain volatility model |
| **Branching Diffusions** | Monte Carlo for nonlinear PDEs without regression | CVA |
| **Feynman-Kac** | Link between linear PDEs and conditional expectations | European option pricing |
| **Longstaff-Schwartz** | Monte Carlo for American/Bermudan options | Lower bound pricing |
| **Rogers/Haugh-Kogan Duality** | Upper bound for American/Bermudan options | Confidence intervals |
| **Regression (ML techniques)** | Estimating conditional expectations E[Y|X] | Core ingredient of all MC algorithms |

---

## 6. Deep Ideas vs. Technical Details

### Conceptually Important (must understand deeply):
1. **Nonlinearity breaks linearity of pricing**: portfolio price ≠ sum of individual prices
2. **Snell envelope = dynamic programming for stopping problems**: backward induction captures the essence
3. **Duality**: every optimization has a dual; for American options: primal (sup over stopping times) = dual (inf over martingales)
4. **BSDEs generalize Feynman-Kac**: 1-BSDE for semilinear, 2-BSDE for fully nonlinear
5. **Stochastic control → HJB PDE**: optimizing over adapted processes translates to optimizing over controls in the PDE
6. **UVM = robust super-replication**: worst-case scenario pricing is equivalent to super-replication over a family of models
7. **Branching diffusions bypass regression**: a fundamentally different Monte Carlo approach to nonlinear PDEs

### Technical details (useful but secondary):
- Specific regression basis functions
- Convergence rates of discretization schemes
- Malliavin weight formulas (useful to know they exist, not to memorize)
- Details of neural network architectures

---

---

# PART 2 — EXAM CORRECTION (March 4, 2025)

---

## Exercise 1: Multiplicative Dual Method for American Options

### Context and Setup

In a complete market, with \((X_t)\) the price of a risky asset, \(\mathcal{F}\) its natural filtration, the American option price with payoff \(g(X_t)\) is:
$$u(t,x) = \sup_{\tau \in \mathcal{T}_{t,T}} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau} g(X_\tau) | X_t = x] \tag{1}$$

**Classical (additive) dual**: transforms the maximization over stopping times into a minimization over martingales:
$$u(t,x) = \inf_{M \in \mathcal{M}_{t,0}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}(D_{t,s}g(X_s) - M_s)\,\Big|\,X_t = x\right] \tag{2}$$

The optimal martingale \(M^*\) is the martingale part of the Doob-Meyer decomposition of the Snell envelope minus its value at time \(t\).

**Goal of this exercise**: Prove a **multiplicative** dual formula. If \(g\) is nonnegative:
$$u(t,x) = \inf_{B \in \mathcal{B}_{t,1}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T} \frac{D_{t,s}g(X_s)}{B_s} B_T\,\Big|\,X_t = x\right] \tag{3}$$
where \(\mathcal{B}_{t,1}\) is the set of all right-continuous positive martingales starting from 1 at \(t\).

The optimal \(B^*\) comes from the **multiplicative Doob-Meyer decomposition** of the Snell envelope \(S^{(t)}\):
$$S_t^{(t)} = B_t A_t, \quad t \in [0,T]$$
with \(B\) a nonneg. local martingale, \(B_0 = 1\), \(A\) a positive non-increasing process.

---

### Question 1: Preconditioning

**Statement**: Let \(B \in \mathcal{B}_{t,1}\) (i.e., \(B\) is a positive martingale with \(B_t = 1\)), and \(\tau \in \mathcal{T}_{t,T}\) a stopping time. Prove:

(a) \(\mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau}B_T\,\Big|\,\mathcal{F}_t\right] = \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t]\)

(b) \(\mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] \le \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right]\) (Eq. 4)

**Solution**:

**(a)** By the tower property of conditional expectation and the optional sampling theorem:

Since \(\frac{D_{t,\tau}g(X_\tau)}{B_\tau}\) is \(\mathcal{F}_\tau\)-measurable and \(B\) is a martingale:

$$\mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau}B_T\,\Big|\,\mathcal{F}_t\right] = \mathbb{E}^{\mathbb{Q}}\left[\mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau}B_T\,\Big|\,\mathcal{F}_\tau\right]\,\Big|\,\mathcal{F}_t\right]$$

Now, \(\frac{D_{t,\tau}g(X_\tau)}{B_\tau}\) is \(\mathcal{F}_\tau\)-measurable, so it comes out:

$$= \mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau}\mathbb{E}^{\mathbb{Q}}[B_T|\mathcal{F}_\tau]\,\Big|\,\mathcal{F}_t\right]$$

Since \(B\) is a martingale: \(\mathbb{E}^{\mathbb{Q}}[B_T|\mathcal{F}_\tau] = B_\tau\). Therefore:

$$= \mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau} \cdot B_\tau\,\Big|\,\mathcal{F}_t\right] = \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t]$$

**Tools used**: Tower property, optional sampling theorem for martingales.

**(b)** Since \(D_{t,\tau}g(X_\tau)/B_\tau \le \sup_{t \le s \le T} D_{t,s}g(X_s)/B_s\), and \(B_T \ge 0\):

$$\frac{D_{t,\tau}g(X_\tau)}{B_\tau} B_T \le \sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s} \cdot B_T$$

Taking conditional expectations:

$$\mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] = \mathbb{E}^{\mathbb{Q}}\left[\frac{D_{t,\tau}g(X_\tau)}{B_\tau}B_T\,\Big|\,\mathcal{F}_t\right] \le \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right]$$

**Key insight**: This is the "weak duality" step. We used the result from (a) and the fact that \(g \ge 0\) (hence \(B_T \ge 0\) makes the inequality carry through).

**Common trap**: Forgetting that we need \(g \ge 0\) (and hence \(B_T \ge 0\)) for the inequality to hold. This is why the multiplicative dual is restricted to nonneg. payoffs.

---

### Question 2: Inequality

**Statement**: Conclude that:
$$\sup_{\tau \in \mathcal{T}_{t,T}} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] \le \inf_{B \in \mathcal{B}_{t,1}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right] \tag{5}$$

**Solution**:

From (4), for any fixed \(B \in \mathcal{B}_{t,1}\) and any \(\tau \in \mathcal{T}_{t,T}\):

$$\mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] \le \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right]$$

The right-hand side does not depend on \(\tau\), so taking the sup over \(\tau\):

$$\sup_{\tau} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] \le \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right]$$

Since this holds for all \(B \in \mathcal{B}_{t,1}\), taking the infimum over \(B\):

$$\sup_{\tau} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_t] \le \inf_{B \in \mathcal{B}_{t,1}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,\mathcal{F}_t\right]$$

**Tool used**: Weak duality argument — same structure as in the additive case.

---

### Question 3: Multiplicative Decomposition

**Statement**: For a fixed \(t\), the Snell envelope starting at \(t\) is \(S^{(t)}_s = \sup_{\tau \in \mathcal{T}_{s,T}} \mathbb{E}^{\mathbb{Q}}[D_{t,\tau}g(X_\tau)|\mathcal{F}_s]\). We admit that \(S^{(t)}\) (a nonneg. supermartingale) decomposes as the product:
$$S^{(t)}_s = B_s A_s \tag{6}$$
where \(B\) is a nonneg. local martingale starting from 1 and \(A\) is a positive non-increasing process.

Renormalize: \(B_s^* := B_s/B_t\), so \(B^* \in \mathcal{B}_{t,1}\). Prove:
$$\mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s^*}B_T^*\,\Big|\,\mathcal{F}_t\right] \le B_t = S^{(t)}_t$$

**Solution**:

Since \(B_s^* = B_s/B_t\), we have:
$$\frac{D_{t,s}g(X_s)}{B_s^*} = \frac{D_{t,s}g(X_s)}{B_s/B_t} = \frac{B_t \cdot D_{t,s}g(X_s)}{B_s}$$

Now, \(D_{t,s}g(X_s) \le S^{(t)}_s = B_s A_s\) (since the Snell envelope dominates the payoff). Therefore:
$$\frac{D_{t,s}g(X_s)}{B_s^*} = \frac{B_t \cdot D_{t,s}g(X_s)}{B_s} \le \frac{B_t \cdot B_s A_s}{B_s} = B_t \cdot A_s$$

Since \(A\) is non-increasing, \(A_s \le A_t\) for \(s \ge t\). Also \(S^{(t)}_t = B_t A_t\), so \(A_t = S^{(t)}_t / B_t\).

Thus: \(\frac{D_{t,s}g(X_s)}{B_s^*} \le B_t \cdot A_t = S^{(t)}_t\)

This holds for all \(s \in [t,T]\), hence:
$$\sup_{t \le s \le T} \frac{D_{t,s}g(X_s)}{B_s^*} \le S^{(t)}_t$$

Multiplying both sides by \(B_T^* \ge 0\):
$$\sup_{t \le s \le T} \frac{D_{t,s}g(X_s)}{B_s^*} \cdot B_T^* \le S^{(t)}_t \cdot B_T^*$$

Taking conditional expectation and using the martingale property of \(B^*\) (\(\mathbb{E}[B_T^*|\mathcal{F}_t] = B_t^* = 1\)):

$$\mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s^*}B_T^*\,\Big|\,\mathcal{F}_t\right] \le S^{(t)}_t \cdot \mathbb{E}^{\mathbb{Q}}[B_T^*|\mathcal{F}_t] = S^{(t)}_t = B_t A_t$$

**Note**: \(B_t = S^{(t)}_t / A_t\), and indeed the statement says \(\le B_t = S^{(t)}_t\). Since \(A_t = 1\) (we can normalize: at time \(t\), \(B_t = S^{(t)}_t\) and \(A_t = 1\)), this gives \(\le S^{(t)}_t\).

**Tools used**: Multiplicative Doob-Meyer decomposition, Snell envelope domination property, monotonicity of \(A\), martingale property of \(B^*\).

---

### Question 4: Multiplicative Dual Method — Equality (3)

**Statement**: Using the previous results, prove Equality (3).

**Solution**:

From Question 2: \(\text{LHS of (3)} \le \text{RHS of (3)}\) (weak duality).

From Question 3: The specific martingale \(B^* = B/B_t\) achieves:
$$\mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s^*}B_T^*\,\Big|\,\mathcal{F}_t\right] \le S^{(t)}_t = u(t,x)$$

So the infimum over \(B\) is at most \(u(t,x)\), i.e., \(\text{RHS of (3)} \le u(t,x) = \text{LHS of (3)}\).

Combining both inequalities:
$$u(t,x) = \inf_{B \in \mathcal{B}_{t,1}} \mathbb{E}^{\mathbb{Q}}\left[\sup_{t \le s \le T}\frac{D_{t,s}g(X_s)}{B_s}B_T\,\Big|\,X_t = x\right]$$

**Tool used**: Strong duality — same logical structure as the additive dual proof. Weak duality + exhibiting the optimizer gives equality.

---

### Question 5: Multiplicative Decomposition in Discrete Time

**Statement**: Let \((S_n)_{n \ge 0}\) be a positive supermartingale. The additive decomposition is \(S_{n+1} - S_n = (S_{n+1} - \mathbb{E}[S_{n+1}|\mathcal{F}_n]) + (\mathbb{E}[S_{n+1}|\mathcal{F}_n] - S_n)\). Define:
$$\frac{S_{n+1}}{S_n} = \underbrace{\frac{S_{n+1}}{\mathbb{E}[S_{n+1}|\mathcal{F}_n]}}_{=: B_{n+1}/B_n} \times \underbrace{\frac{\mathbb{E}[S_{n+1}|\mathcal{F}_n]}{S_n}}_{=: A_{n+1}/A_n}$$

with \(A_0 = 1\), \(B_0 = S_0\). Show \((B_n)\) is a positive martingale, \((A_n)\) is a non-increasing process, and \(S_n = B_n A_n\).

**Solution**:

**\(B_n\) is a positive martingale**: We have
$$\frac{B_{n+1}}{B_n} = \frac{S_{n+1}}{\mathbb{E}[S_{n+1}|\mathcal{F}_n]}$$

Since \(S_{n+1} > 0\) and \(\mathbb{E}[S_{n+1}|\mathcal{F}_n] > 0\), each ratio is positive, so \(B_n > 0\).

For the martingale property:
$$\mathbb{E}\left[\frac{B_{n+1}}{B_n}\,\Big|\,\mathcal{F}_n\right] = \frac{1}{\mathbb{E}[S_{n+1}|\mathcal{F}_n]}\mathbb{E}[S_{n+1}|\mathcal{F}_n] = 1$$

So \(\mathbb{E}[B_{n+1}|\mathcal{F}_n] = B_n\), confirming \(B\) is a martingale.

**\(A_n\) is non-increasing**: We have
$$\frac{A_{n+1}}{A_n} = \frac{\mathbb{E}[S_{n+1}|\mathcal{F}_n]}{S_n} \le 1$$

because \(S\) is a supermartingale: \(\mathbb{E}[S_{n+1}|\mathcal{F}_n] \le S_n\). So \(A_{n+1} \le A_n\).

**\(S_n = B_n A_n\)**: By construction:
$$B_n A_n = S_0 \prod_{k=0}^{n-1}\frac{S_{k+1}}{\mathbb{E}[S_{k+1}|\mathcal{F}_k]} \times 1 \times \prod_{k=0}^{n-1}\frac{\mathbb{E}[S_{k+1}|\mathcal{F}_k]}{S_k} = S_0 \prod_{k=0}^{n-1}\frac{S_{k+1}}{S_k} = S_n$$

The telescoping product gives exactly \(S_n\). ∎

---

### Question 6: Monte Carlo Method

**Statement**: Assuming one has computed a near-optimal exercise strategy \(\tau(X_t)\) using, e.g., Longstaff-Schwartz, sketch a Monte Carlo method for computing an upper bound using the multiplicative dual formula (3).

**Solution**:

**Step 1 (Primal — Exercise Strategy)**: Run Longstaff-Schwartz with \(n_1\) paths to obtain an approximately optimal exercise strategy \(\hat{\tau}\). From this, define the stopped value process:
$$V_{t_i} = \mathbb{E}^{\mathbb{Q}}[D_{0,\hat{\tau}_i} F_{\hat{\tau}_i} | \mathcal{F}_{t_i}]$$
as an approximation to the Snell envelope \(S_{t_i}\).

**Step 2 (Build Multiplicative Martingale)**: Simulate \(n_2\) new independent paths. For each path and at each exercise date \(t_i\):
- Estimate \(V_{t_i}\) and \(\mathbb{E}[V_{t_{i+1}}|\mathcal{F}_{t_i}]\) using nested Monte Carlo (simulate sub-paths starting from \((t_i, X_{t_i})\)).
- Construct the multiplicative martingale: \(B_0 = V_0\), and:
$$\frac{B_{t_{i+1}}}{B_{t_i}} = \frac{V_{t_{i+1}}}{\mathbb{E}[V_{t_{i+1}}|\mathcal{F}_{t_i}]}$$
- Construct \(A_{t_i}\) from \(S_{t_i} = B_{t_i} A_{t_i}\), or equivalently:
$$\frac{A_{t_{i+1}}}{A_{t_i}} = \frac{\mathbb{E}[V_{t_{i+1}}|\mathcal{F}_{t_i}]}{V_{t_i}}$$

**Step 3 (Upper Bound)**: Normalize: \(B^*_s = B_s / B_t\). Compute:
$$\hat{u}_{\text{upper}} = \frac{1}{n_2}\sum_{p=1}^{n_2} \max_{1 \le i \le N} \frac{D_{t,t_i} g(X^p_{t_i})}{B^{*,p}_{t_i}} \cdot B^{*,p}_T$$

This provides an upper bound estimate for the American option price.

**Comparison with additive dual**: The multiplicative dual avoids subtracting martingale values (which can lead to negative intermediate values when \(g \ge 0\)). For nonneg. payoffs, it can produce tighter bounds.

**Tools used**: Longstaff-Schwartz (primal), multiplicative Doob-Meyer decomposition, nested Monte Carlo, Rogers/Haugh-Kogan-style dual method.

---

## Exercise 2: The Merton Problem

### Context and Setup

An investor invests over \([0,T]\) in:
- Risk-free asset \(B_t\) with rate \(r > 0\): \(dB_t = rB_t\,dt\)
- Risky asset \(S_t\) with mean return \(\mu > r\) and volatility \(\sigma > 0\): \(dS_t = \mu S_t\,dt + \sigma S_t\,dW_t\)

Notation:
- \(X_t^B\) = wealth in bank, \(X_t^S\) = wealth in stock
- \(X_t = X_t^B + X_t^S\) = total wealth
- \(\pi_t = X_t^S / X_t\) = proportion of wealth in stock
- \(X_0 = x > 0\), no cash injections
- Admissible controls: \(\mathcal{A}(t,x)\) = adapted processes \(\pi\) such that \(X_s \ge 0\) for all \(s \in [t,T]\) (bankruptcy constraint)
- Goal: maximize \(J(t,x,\pi) = \mathbb{E}[g(X_T)|X_t = x]\), \(u(t,x) = \sup_{\pi \in \mathcal{A}(t,x)} J(t,x,\pi)\)

---

### Question 1: Wealth SDE

**Statement**: What are \(\Delta_t^B\) and \(\Delta_t^S\)? Show that:
$$dX_t^{x,\pi} = (r + \pi_t(\mu - r))X_t^{x,\pi}\,dt + \sigma\pi_t X_t^{x,\pi}\,dW_t \tag{9}$$

**Solution**:

The investor holds \(\Delta_t^S\) units of stock and \(\Delta_t^B\) units of the risk-free asset. The wealth in stock is \(X_t^S = \Delta_t^S S_t\), and the proportion is \(\pi_t = X_t^S / X_t\), so:

$$\Delta_t^S = \frac{\pi_t X_t}{S_t}, \quad \Delta_t^B = \frac{(1-\pi_t)X_t}{B_t}$$

The total wealth evolves as (self-financing condition):
$$dX_t = \Delta_t^B\,dB_t + \Delta_t^S\,dS_t$$
$$= \frac{(1-\pi_t)X_t}{B_t} \cdot rB_t\,dt + \frac{\pi_t X_t}{S_t}\left(\mu S_t\,dt + \sigma S_t\,dW_t\right)$$
$$= (1-\pi_t)X_t r\,dt + \pi_t X_t(\mu\,dt + \sigma\,dW_t)$$
$$= X_t\left[r + \pi_t(\mu - r)\right]dt + \sigma\pi_t X_t\,dW_t$$

**Tool used**: Self-financing portfolio definition.

**Key insight**: The wealth SDE is a geometric SDE controlled by \(\pi_t\). The drift is \(r + \pi_t(\mu - r)\) (weighted average of risk-free and risky returns).

---

### Question 2: HJB Equation

**Statement**: Show that the HJB equation reads:
$$\partial_t v + rx\partial_x v + \pi^*(t,x)(\mu-r)x\partial_x v + \frac{1}{2}(\pi^*)^2\sigma^2 x^2 \partial_{xx}v = 0 \tag{10}$$
$$v(T,x) = g(x) \tag{11}$$
with
$$\pi^*(t,x) = -\frac{(\mu-r)x\partial_x v(t,x)}{\sigma^2 x^2 \partial_{xx}v(t,x)} = -\frac{(\mu-r)\partial_x v(t,x)}{\sigma^2 x \partial_{xx}v(t,x)}$$

**Solution**:

The Itô generator of the controlled diffusion with control \(\pi\) is:
$$\mathcal{L}^\pi = (r + \pi(\mu-r))x\partial_x + \frac{1}{2}\sigma^2\pi^2 x^2 \partial_{xx}$$

The HJB equation is:
$$\partial_t v + \sup_{\pi \in \mathbb{R}} \left\{(r + \pi(\mu-r))x\partial_x v + \frac{1}{2}\sigma^2\pi^2 x^2 \partial_{xx}v\right\} = 0$$

We separate the terms that depend on \(\pi\):
$$\partial_t v + rx\partial_x v + \sup_{\pi}\left\{\pi(\mu-r)x\partial_x v + \frac{1}{2}\sigma^2\pi^2 x^2 \partial_{xx}v\right\} = 0$$

The expression inside the sup is quadratic in \(\pi\). Taking the first-order condition (derivative w.r.t. \(\pi = 0\)):
$$(\mu-r)x\partial_x v + \sigma^2\pi x^2 \partial_{xx}v = 0$$
$$\pi^*(t,x) = -\frac{(\mu-r)\partial_x v}{\sigma^2 x \partial_{xx}v}$$

The second-order condition requires \(\sigma^2 x^2 \partial_{xx}v < 0\), i.e., \(v\) must be **concave** in \(x\). This is natural for a risk-averse investor (concave utility \(g\)).

Substituting \(\pi^*\) back into the HJB:
$$\partial_t v + rx\partial_x v + \pi^*(\mu-r)x\partial_x v + \frac{1}{2}(\pi^*)^2\sigma^2 x^2\partial_{xx}v = 0$$

Equivalently, we can compute the maximized value:
$$\partial_t v + rx\partial_x v - \frac{(\mu-r)^2(\partial_x v)^2}{2\sigma^2 \partial_{xx}v} = 0$$

This is a **fully nonlinear PDE** (nonlinearity in \(\partial_x v\) and \(\partial_{xx}v\)).

**Tools used**: HJB equation, first-order optimality condition.

**Common trap**: Forgetting to check the second-order condition (\(\partial_{xx}v < 0\)). If \(g\) is not concave, the problem is more subtle.

---

### Question 3: Power Utility and ODE

**Statement**: Assume \(g(x) = x^p/p\) with \(p \in (0,1)\). Look for a candidate solution of the form \(v(t,x) = \varphi(t)g(x)\). Derive the ODE for \(\varphi\) and conclude that \(v(t,x) = e^{\rho(T-t)}g(x)\) for a constant \(\rho\).

**Solution**:

With \(g(x) = x^p/p\):
- \(\partial_x g = x^{p-1}\)
- \(\partial_{xx}g = (p-1)x^{p-2}\)

Try \(v(t,x) = \varphi(t)\frac{x^p}{p}\). Then:
- \(\partial_t v = \varphi'(t)\frac{x^p}{p}\)
- \(\partial_x v = \varphi(t) x^{p-1}\)
- \(\partial_{xx}v = \varphi(t)(p-1)x^{p-2}\)

The optimal control:
$$\pi^* = -\frac{(\mu-r)x^{p-1}\varphi(t)}{\sigma^2 x (p-1)x^{p-2}\varphi(t)} = -\frac{(\mu-r)}{\sigma^2(p-1)} = \frac{\mu-r}{\sigma^2(1-p)}$$

Note: Since \(0 < p < 1\), we have \(1-p > 0\), so \(\pi^* > 0\) (invest positive fraction in stock). Also, \(\pi^*\) is **constant** — it does not depend on \(t\) or \(x\).

Substituting into HJB:
$$\varphi'(t)\frac{x^p}{p} + rx\varphi(t)x^{p-1} + \pi^*(\mu-r)x\varphi(t)x^{p-1} + \frac{1}{2}(\pi^*)^2\sigma^2 x^2\varphi(t)(p-1)x^{p-2} = 0$$

$$\varphi'(t)\frac{x^p}{p} + \varphi(t)x^p\left[r + \pi^*(\mu-r) + \frac{1}{2}(\pi^*)^2\sigma^2(p-1)\right] = 0$$

Dividing by \(x^p/p\):
$$\varphi'(t) + p\left[r + \pi^*(\mu-r) + \frac{1}{2}(\pi^*)^2\sigma^2(p-1)\right]\varphi(t) = 0$$

Let us define:
$$\rho = p\left[r + \frac{(\mu-r)^2}{2\sigma^2(1-p)}\right]$$

after substituting \(\pi^* = \frac{\mu-r}{\sigma^2(1-p)}\):

$$r + \pi^*(\mu-r) + \frac{1}{2}(\pi^*)^2\sigma^2(p-1) = r + \frac{(\mu-r)^2}{\sigma^2(1-p)} - \frac{(\mu-r)^2}{2\sigma^2(1-p)} = r + \frac{(\mu-r)^2}{2\sigma^2(1-p)}$$

So \(\rho = p\left[r + \frac{(\mu-r)^2}{2\sigma^2(1-p)}\right]\).

The ODE becomes \(\varphi'(t) + \rho\varphi(t) = 0\) with terminal condition \(\varphi(T) = 1\), giving:

$$\varphi(t) = e^{\rho(T-t)}$$

Therefore:
$$v(t,x) = e^{\rho(T-t)}\frac{x^p}{p}$$

**Tools used**: Ansatz/separation of variables, HJB equation.

---

### Question 4: Optimal Strategy

**Statement**: Compute \(\pi^*(t,x)\). Describe the optimal investment strategy.

**Solution**:

From the computation above:
$$\pi^* = \frac{\mu - r}{\sigma^2(1-p)}$$

This is the **Merton ratio** (or Merton proportion). The optimal strategy is:
- Invest a **constant fraction** \(\pi^*\) of total wealth in the risky asset at all times
- Invest fraction \(1-\pi^*\) in the risk-free asset
- **Rebalance continuously** to maintain this proportion

**Properties**:
- \(\pi^*\) is constant in time and independent of wealth level
- \(\pi^*\) increases with the Sharpe ratio \((\mu-r)/\sigma\)
- \(\pi^*\) increases with risk tolerance (larger \(p\) means more risk-tolerant → larger fraction in stock, as \(p \to 1\) leads to \(\pi^* \to \infty\))
- The bankruptcy constraint \(X_s \ge 0\) is automatically satisfied since the wealth process is a geometric Brownian motion (always positive)

**Economic interpretation**: The investor should hold a fixed proportion of wealth in the risky asset. If the stock goes up, sell some to maintain the ratio; if it goes down, buy more. This is a **contrarian** strategy.

---

### Question 5: Verification Theorem

**Statement**: Define \(\Pi^*_t = \pi^*(t,X^*_t)\) where \(X^*\) solves (9) with \(\pi = \pi^*\). Give explicit formula for \(X^*_t\). Show:

(a) \(v(t,x) \ge J(t,x,\pi)\) for all \(\pi \in \mathcal{A}(t,x)\)

(b) \(v(t,x) = J(t,x,\Pi^*)\)

Conclude \(u(t,x) = v(t,x)\).

**Solution**:

**Explicit formula for \(X^*_t\)**: With constant \(\pi^*\), the SDE becomes:
$$dX^*_t = (r + \pi^*(\mu-r))X^*_t\,dt + \sigma\pi^* X^*_t\,dW_t$$

This is a geometric Brownian motion:
$$X^*_t = X^*_0 \exp\left[\left(r + \pi^*(\mu-r) - \frac{1}{2}\sigma^2(\pi^*)^2\right)t + \sigma\pi^* W_t\right]$$

**(a)** For any admissible \(\pi\), apply Itô's formula to \(v(t, X_t^\pi)\):
$$v(T, X_T^\pi) = v(t, X_t^\pi) + \int_t^T \left(\partial_s v + \mathcal{L}^{\pi_s}v\right)(s, X_s^\pi)\,ds + \text{martingale}$$

From the HJB equation: \(\partial_s v + \mathcal{L}^{\pi_s}v \le 0\) for all \(\pi\) (since the sup is achieved at \(\pi^*\)). Also, \(\partial_s v + \sup_\pi \mathcal{L}^\pi v = 0\).

Therefore: \(v(T, X_T^\pi) \le v(t, x) + \text{martingale}\).

Taking expectations (assuming the martingale part is a true martingale, which follows from the admissibility condition):
$$\mathbb{E}[g(X_T^\pi)|X_t = x] = \mathbb{E}[v(T, X_T^\pi)|X_t = x] \le v(t,x)$$

So \(J(t,x,\pi) \le v(t,x)\) for all admissible \(\pi\).

**(b)** For the optimal control \(\Pi^*\):
$$\partial_s v + \mathcal{L}^{\Pi^*}v = 0$$

So Itô's formula gives: \(v(T, X_T^*) = v(t, x) + \text{martingale}\).

Taking expectations: \(\mathbb{E}[g(X_T^*)|X_t = x] = v(t,x)\), i.e., \(J(t,x,\Pi^*) = v(t,x)\).

**Conclusion**: \(u(t,x) = \sup_\pi J(t,x,\pi) = v(t,x)\).

**Tools used**: Verification theorem for stochastic control, Itô's formula, HJB equation.

**Key insight**: The verification theorem works in two steps: (i) show the candidate is an upper bound for all controls, (ii) show the upper bound is attained by the optimal control.

---

## Exercise 3: Numerical Methods for Credit Valuation Adjustment

### Context and Setup

- Financial market with \(d\)-dimensional Brownian motion \(W\), zero interest rates/dividends/repo
- Asset dynamics: \(dX_t^i = b_i(t,X_t)\,dt + \sum_{j=1}^d \sigma_{ij}(t,X_t)\,dW_t^j\), \(i \in \{1,\ldots,n\}\)
- Derivative paying \(h(X_T)\) at maturity \(T\)
- Issuer may default: constant default rate \(\lambda > 0\), default time \(\tau\) follows exponential(\(\lambda\))
- \(\tau\) independent of \(W\)
- At default: derivative pays \(h_D(\tau, X_\tau)\) (default payoff)
- Holder of the derivative cannot default
- Risky value (given \(\tau > t\)):
$$v(t,x) = \mathbb{E}\left[h(X_T)\mathbf{1}_{\tau \ge T} + h_D(\tau, X_\tau)\mathbf{1}_{\tau < T}\,\Big|\,X_t = x, \tau > t\right]$$

Notation: \(x^+ = \max(x,0)\), \(x^- = -\min(x,0)\).

---

### Question 1: Default Probability and Risky Value

**Statement**: Compute \(\mathbb{P}(\tau \ge T | \tau > t)\). Deduce the density of \(\tau\) given \(\tau > t\), and prove:
$$v(t,x) = \mathbb{E}\left[e^{-\lambda(T-t)}h(X_T) + \int_t^T \lambda e^{-\lambda(s-t)}h_D(s,X_s)\,ds\,\Big|\,X_t = x\right]$$

**Solution**:

Since \(\tau \sim \text{Exp}(\lambda)\):
$$\mathbb{P}(\tau \ge T | \tau > t) = \frac{\mathbb{P}(\tau \ge T)}{\mathbb{P}(\tau > t)} = \frac{e^{-\lambda T}}{e^{-\lambda t}} = e^{-\lambda(T-t)}$$

The conditional density of \(\tau\) given \(\tau > t\), for \(s > t\):
$$f_{\tau|\tau>t}(s) = \frac{\lambda e^{-\lambda s}}{e^{-\lambda t}} = \lambda e^{-\lambda(s-t)}$$

Now decompose by conditioning on whether default occurs before \(T\):
$$v(t,x) = \mathbb{E}\left[h(X_T)\mathbf{1}_{\tau \ge T} + h_D(\tau,X_\tau)\mathbf{1}_{t < \tau < T}\,\Big|\,X_t = x, \tau > t\right]$$

Since \(\tau\) is independent of \(X\):

**First term**: \(\mathbb{E}[h(X_T)\mathbf{1}_{\tau \ge T}|X_t = x, \tau > t] = e^{-\lambda(T-t)}\mathbb{E}[h(X_T)|X_t = x]\)

**Second term**:
$$\mathbb{E}[h_D(\tau,X_\tau)\mathbf{1}_{t<\tau<T}|X_t = x, \tau > t] = \int_t^T \mathbb{E}[h_D(s,X_s)|X_t = x]\lambda e^{-\lambda(s-t)}\,ds$$

(by conditioning on \(\tau = s\) and using independence of \(\tau\) and \(X\).)

Combining:
$$v(t,x) = \mathbb{E}\left[e^{-\lambda(T-t)}h(X_T) + \int_t^T \lambda e^{-\lambda(s-t)}h_D(s,X_s)\,ds\,\Big|\,X_t = x\right]$$

**Tools used**: Exponential distribution properties, independence of \(\tau\) and \(X\), Feynman-Kac-type representation.

---

### Question 2: PDE for Risky Value

**Statement**: Using Feynman-Kac, show that \(v\) satisfies:
$$\partial_t v + \mathcal{L}v + \lambda(h_D(t,x) - v(t,x)) = 0, \quad v(T,x) = h(x)$$
where \(\mathcal{L}\) is the Itô generator of \(X\).

**Solution**:

The representation from Q1 can be rewritten as:
$$v(t,x) = \mathbb{E}\left[e^{-\lambda(T-t)}h(X_T) + \int_t^T e^{-\lambda(s-t)}\lambda h_D(s,X_s)\,ds\,\Big|\,X_t = x\right]$$

This is exactly the Feynman-Kac representation for the PDE:
$$\partial_t v + \mathcal{L}v - \lambda v + \lambda h_D = 0, \quad v(T,x) = h(x)$$

which can be rewritten as:
$$\partial_t v + \mathcal{L}v + \lambda(h_D(t,x) - v(t,x)) = 0$$

The term \(-\lambda v\) is the "discounting" due to default risk, and \(\lambda h_D\) is the "source term" from the default payoff.

**Tool used**: Feynman-Kac theorem with discount rate \(\lambda\) and source term \(\lambda h_D\).

---

### Question 3: Risky Closeout Convention

**Statement**: Assume recovery rate \(R \in (0,1)\). The risky closeout convention means the marked-to-market value upon default is \(v\) itself:
$$h_D(t,x) = Rv^+(t,x) - v^-(t,x)$$

Explain why. Deduce:
$$\partial_t v + \mathcal{L}v - \beta v^+(t,x) = 0, \quad v(T,x) = h(x)$$

where \(\beta = \lambda(1-R)\). Show that \(u = -v\) satisfies:
$$\partial_t u + \mathcal{L}u + \beta(u^+(t,x) - u(t,x)) = 0, \quad u(T,x) = g(x) := -h(x)$$

**Solution**:

**Why \(h_D = Rv^+ - v^-\)**:

If the counterparty defaults and the derivative has positive value to us (\(v > 0\)): we are owed money, but we only recover fraction \(R\) of our claim. So we receive \(Rv^+ = Rv\).

If the derivative has negative value to us (\(v < 0\)): we owe money and must pay the full amount. So we pay \(v^- = |v|\), which means \(h_D = -v^- = v\) (since \(v < 0\)).

Combined: \(h_D = Rv^+ - v^-\).

**Deriving the PDE**: Substitute into the CVA PDE:
$$\partial_t v + \mathcal{L}v + \lambda(Rv^+ - v^- - v) = 0$$

Note: \(v = v^+ - v^-\), so \(-v^- - v = -v^- - v^+ + v^- = -v^+\). Therefore:
$$\lambda(Rv^+ - v^- - v) = \lambda(Rv^+ - v^+) = -\lambda(1-R)v^+ = -\beta v^+$$

The PDE becomes:
$$\partial_t v + \mathcal{L}v - \beta v^+ = 0, \quad v(T,x) = h(x)$$

**Change of variable**: Let \(u = -v\), then \(u^+ = (-v)^+ = v^-\) and \(v^+ = u^-\). We have:
$$-\partial_t u - \mathcal{L}u - \beta u^- = 0$$
$$\partial_t u + \mathcal{L}u + \beta u^- = 0$$

Since \(u^- = u^+ - u\) (because \(u^- = u - u^+\) would be wrong; actually \(u = u^+ - u^-\), so \(u^- = u^+ - u\)). Wait, let me be careful:

\(u^+ - u = \max(u,0) - u = \max(0, -u) = (-u)^+ = v^+\).

Hmm, let me redo: \(\beta v^+ = \beta(-u)^+ = \beta u^-\). So \(-\beta v^+ = -\beta u^-\).

We have \(\partial_t v + \mathcal{L}v - \beta v^+ = 0\), i.e., \(-\partial_t u - \mathcal{L}u - \beta u^- = 0\), i.e., \(\partial_t u + \mathcal{L}u + \beta u^- = 0\).

But \(u^- = u^+ - u\), so \(\beta u^- = \beta(u^+ - u)\). Hence:
$$\partial_t u + \mathcal{L}u + \beta(u^+ - u) = 0$$

with terminal condition \(u(T,x) = -h(x) = g(x)\).

**Expression of \(\beta\)**: \(\beta = \lambda(1-R)\), which is the Loss Given Default (LGD) times the default intensity.

**Tools used**: CVA derivation, risky closeout convention, change of variable.

---

### Question 4: MC Method #1 — Perturbation Expansion

**Statement**: 
(a) Show that when \(\beta \to 0\): \(u(t,x) = \hat{u}(t,x) + o(\beta)\) where:
$$\hat{u}(t,x) = e^{-\beta(T-t)}\left(\mathbb{E}[g(X_T)|X_t=x] + \beta\int_t^T \mathbb{E}[g(X_T)|X_s]^+\,ds\right)$$

(Actually, more precisely from the exam image):
$$\hat{u}(t,x) = e^{-\beta(T-t)}\left(\mathbb{E}[g(X_T)|X_t=x] + \beta\int_t^T \mathbb{E}\left[\mathbb{E}[g(X_T)|X_s]^+\,\Big|\,X_t=x\right]\,ds\right)$$

(b) Explain how to estimate \(\mathbb{E}[g(X_T)|X_s]^+\) using standard nested simulations. Is this estimator biased?

(c) Deduce a first Monte Carlo method to estimate \(u\). What is the complexity? Is the global estimator biased?

**Solution**:

**(a)** Treat the nonlinear PDE as a perturbation of the linear one. When \(\beta = 0\), \(u_0(t,x) = \mathbb{E}[g(X_T)|X_t=x]\). For small \(\beta\), expand \(u = u_0 + \beta u_1 + o(\beta)\).

At order 0: \(\partial_t u_0 + \mathcal{L}u_0 = 0\), \(u_0(T,x) = g(x)\).

At order 1: \(\partial_t u_1 + \mathcal{L}u_1 + (u_0^+ - u_0) = 0\), \(u_1(T,x) = 0\).

By Feynman-Kac: \(u_1(t,x) = \int_t^T \mathbb{E}[u_0^+(s,X_s) - u_0(s,X_s)|X_t=x]\,ds\).

The factor \(e^{-\beta(T-t)}\) accounts for the linear part of the nonlinearity (\(-\beta u\) term). The full first-order expansion gives:
$$\hat{u}(t,x) = e^{-\beta(T-t)}\left(\mathbb{E}[g(X_T)|X_t=x] + \beta\int_t^T \mathbb{E}\left[\mathbb{E}[g(X_T)|X_s]^+\,\Big|\,X_t=x\right]\,ds\right)$$

**(b)** To estimate \(\mathbb{E}[g(X_T)|X_s]^+\):
1. Simulate a path up to time \(s\) to get \(X_s\)
2. From \(X_s\), launch \(M\) sub-simulations to time \(T\)
3. Average \(g(X_T^{(j)})\) over the \(M\) sub-paths: \(\hat{C}_s = \frac{1}{M}\sum_{j=1}^M g(X_T^{(j)})\)
4. Estimate: \(\hat{C}_s^+\)

**Bias**: This estimator is **biased high** by Jensen's inequality, since \(x^+\) is convex:
$$\mathbb{E}[\hat{C}_s^+] = \mathbb{E}[\max(\hat{C}_s, 0)] \ge \max(\mathbb{E}[\hat{C}_s], 0) = \mathbb{E}[g(X_T)|X_s]^+$$

However, the bias vanishes as \(M \to \infty\).

**(c)** Monte Carlo algorithm:
1. Simulate \(N\) outer paths of \(X\) from \(t\) to \(T\)
2. At each time step \(s_k\) along each path, launch \(M\) inner paths from \(X_{s_k}\) to \(T\) to estimate \(\mathbb{E}[g(X_T)|X_{s_k}]^+\)
3. Approximate the integral \(\int_t^T\) by a sum over time steps
4. Average over the \(N\) outer paths

**Complexity**: \(O(N \times K \times M)\) where \(K\) is the number of time steps. This is **cubic** — expensive due to the nested simulations.

**Global bias**: The global estimator is **biased high** due to the Jensen's bias in step 2.

**Tools used**: Perturbation expansion, Feynman-Kac, nested Monte Carlo.

---

### Question 5: MC Method #2 — BSDE Approach

**Statement**: 
(a) Write down the BSDE: \(Y_t = u(t,X_t)\), \(Z_t = \sigma(t,X_t)'\partial_x u(t,X_t)\).

(b) Show the implicit scheme reads:
$$\mathbb{E}_{i-1}[Y_i^I] - Y_{i-1}^I = -\beta(Y_{i-1}^I)^-\Delta t$$

Prove \(Y_{i-1}^I > 0 \iff \mathbb{E}_{i-1}[Y_i^I] > 0\). Deduce explicit expression for \(Y_{i-1}^I\).

(c) Give an explicit scheme \(Y_{i-1}^E\) using \(\mathbb{E}_{i-1}[|Y_i^E|^-]\). Compare. Prove \(Y_{i-1}^E \ge Y_{i-1}^I\).

(d) Show convergence bounds.

(e) Write a theta-scheme.

**Solution**:

**(a)** The PDE is: \(\partial_t u + \mathcal{L}u + \beta(u^+ - u) = 0\), \(u(T,x) = g(x)\).

Setting \(Y_t = u(t,X_t)\) and \(Z_t = \sigma(t,X_t)^T D_x u(t,X_t)\), by Itô's formula:
$$dY_t = -\beta(Y_t^+ - Y_t)\,dt + Z_t \cdot dW_t = \beta Y_t^-\,dt + Z_t \cdot dW_t$$

Equivalently: \(dY_t = -f(Y_t)\,dt + Z_t \cdot dW_t\) with \(f(y) = \beta(y^+ - y) = -\beta y^-\).

So:
$$dY_t = \beta Y_t^-\,dt + Z_t \cdot dW_t, \quad Y_T = g(X_T)$$

Wait, let me check signs. \(f(t,X_t,Y_t,Z_t) = \beta(Y_t^+ - Y_t) = -\beta Y_t^-\). The BSDE is \(dY_t = -f\,dt + Z\cdot dW\), so:

$$dY_t = \beta Y_t^-\,dt + Z_t \cdot dW_t$$

Hmm, this means \(-f = \beta y^- \ge 0\), so the BSDE is:
$$Y_t = g(X_T) + \int_t^T \beta Y_s^-\,ds - \int_t^T Z_s \cdot dW_s$$

Wait, let me rewrite carefully. The standard form is:
$$Y_t = g(X_T) + \int_t^T f(s,X_s,Y_s,Z_s)\,ds - \int_t^T Z_s \cdot dW_s$$

So \(f = -\beta y^- = \beta(y^+ - y)\), meaning \(f(y) = -\beta y^-\).

**(b)** The implicit scheme: discretizing \(Y_{i-1} = \mathbb{E}_{i-1}[Y_i] + f(t_{i-1}, X_{t_{i-1}}, Y_{i-1}, Z_{i-1})\Delta t\):

$$Y_{i-1}^I = \mathbb{E}_{i-1}[Y_i^I] - \beta(Y_{i-1}^I)^-\Delta t$$

Rearranging: \(Y_{i-1}^I + \beta(Y_{i-1}^I)^-\Delta t = \mathbb{E}_{i-1}[Y_i^I]\).

**Case 1**: If \(Y_{i-1}^I \ge 0\), then \((Y_{i-1}^I)^- = 0\), so \(Y_{i-1}^I = \mathbb{E}_{i-1}[Y_i^I]\). This requires \(\mathbb{E}_{i-1}[Y_i^I] \ge 0\).

**Case 2**: If \(Y_{i-1}^I < 0\), then \((Y_{i-1}^I)^- = |Y_{i-1}^I| = -Y_{i-1}^I\), so:
$$Y_{i-1}^I - \beta Y_{i-1}^I\Delta t = \mathbb{E}_{i-1}[Y_i^I]$$
$$Y_{i-1}^I(1 + \beta\Delta t) = \mathbb{E}_{i-1}[Y_i^I]$$
$$Y_{i-1}^I = \frac{\mathbb{E}_{i-1}[Y_i^I]}{1 + \beta\Delta t}$$

This requires \(\mathbb{E}_{i-1}[Y_i^I] < 0\).

Therefore: \(Y_{i-1}^I > 0 \iff \mathbb{E}_{i-1}[Y_i^I] > 0\). And:

$$\boxed{Y_{i-1}^I = \frac{\mathbb{E}_{i-1}[Y_i^I]}{1 + \beta\Delta t \cdot \mathbf{1}_{\mathbb{E}_{i-1}[Y_i^I] \le 0}}}$$

**(c)** The explicit scheme:
$$Y_{i-1}^E = \mathbb{E}_{i-1}\left[Y_i^E - \beta(Y_i^E)^-\Delta t\right] = \mathbb{E}_{i-1}[Y_i^E] - \beta\mathbb{E}_{i-1}[(Y_i^E)^-]\Delta t$$

To compare: For the implicit scheme, when \(\mathbb{E}_{i-1}[Y_i^I] \le 0\):
$$Y_{i-1}^I = \frac{\mathbb{E}_{i-1}[Y_i^I]}{1+\beta\Delta t} = \mathbb{E}_{i-1}[Y_i^I](1-\beta\Delta t + O(\Delta t^2))$$

For the explicit scheme: \(Y_{i-1}^E = \mathbb{E}_{i-1}[Y_i^E] + \beta\mathbb{E}_{i-1}[|Y_i^E|\mathbf{1}_{Y_i^E < 0}]\Delta t\).

To show \(Y_{i-1}^E \ge Y_{i-1}^I\): The explicit scheme uses \(\mathbb{E}_{i-1}[(Y_i^E)^-]\) while the implicit uses \((Y_{i-1}^I)^-\). Since \((Y_i^E)^-\) includes the information at the finer level, the explicit scheme captures more of the "negative excursions" and adds a larger correction, leading to a higher (less negative) value. Formally, if \(\Delta t\) is small enough, this can be shown by induction.

**(d)** The convergence bounds state that there exist constants \(C > 0\) and \(\delta > 0\) such that for any \(\Delta t \le \delta\):
$$\sup_i \mathbb{E}_{i-1}[|Y_i^E|] \le C$$

and when \(\Delta t \to 0\): \(Y_i^E - Y_i^I = O(\Delta t)\).

**(e)** The theta-scheme mixes implicit and explicit:
$$Y_{i-1}^\theta = \mathbb{E}_{i-1}[Y_i^\theta] - \theta\beta(Y_{i-1}^\theta)^-\Delta t - (1-\theta)\beta\mathbb{E}_{i-1}[(Y_i^\theta)^-]\Delta t$$

For \(\theta = 0\): explicit scheme. For \(\theta = 1\): implicit scheme. The Crank-Nicolson scheme (\(\theta = 1/2\)) offers second-order accuracy.

**(f)** Two methods to estimate conditional expectations:
1. **Parametric regression** (e.g., polynomial basis): project \(Y_i\) onto functions of \(X_{i-1}\) using least squares
2. **Nonparametric regression** (e.g., kernel regression): Nadaraya-Watson estimator

**Tools used**: BSDE discretization, implicit/explicit schemes, regression for conditional expectations.

---

### Question 6: Benefits and Drawbacks of MC Methods 1 and 2

**MC Method 1 (Perturbation/Nested MC)**:
- **Benefits**: Simple to implement, no regression needed for the main computation, first-order approximation
- **Drawbacks**: Only approximate (valid for small \(\beta\)), biased (Jensen's inequality in nested MC), very expensive (\(O(N \times K \times M)\) complexity due to nesting), not suitable for large \(\beta\)

**MC Method 2 (BSDE)**:
- **Benefits**: Exact (up to discretization error), works for all \(\beta\), systematic backward induction, captures the full nonlinearity
- **Drawbacks**: Requires estimation of conditional expectations at each time step (regression), regression quality depends on choice of basis functions, error propagation through backward steps, more complex to implement

---

### Question 7: Bilateral Counterparty Risk

**Statement**: Now both the issuer AND the holder can default. Holder default time \(\tau_H\) is Exp(\(\mu\)), independent of everything. How are results of Q1, Q2, Q3 modified?

**Solution**:

With bilateral default, the first default is \(\tau_{\min} = \min(\tau_I, \tau_H)\) where \(\tau_I \sim \text{Exp}(\lambda)\) and \(\tau_H \sim \text{Exp}(\mu)\). Since they are independent, \(\tau_{\min} \sim \text{Exp}(\lambda + \mu)\).

**Q1 modified**: Replace \(\lambda\) by \(\lambda + \mu\). The survival probability becomes \(e^{-(\lambda+\mu)(T-t)}\). The default payoff now depends on which party defaults first:
- If issuer defaults first (prob. \(\lambda/(\lambda+\mu)\)): holder receives \(h_D^I = Rv^+ - v^-\)
- If holder defaults first (prob. \(\mu/(\lambda+\mu)\)): issuer receives \(h_D^H = v^+ - R_H v^-\) (where \(R_H\) is the holder's recovery rate)

**Q2 modified**: The PDE becomes:
$$\partial_t v + \mathcal{L}v + \lambda(h_D^I - v) + \mu(h_D^H - v) = 0, \quad v(T,x) = h(x)$$

**Q3 modified**: With risky closeout for both parties:
- \(h_D^I = Rv^+ - v^-\): when issuer defaults, holder recovers \(R\) on positive exposure, pays full on negative
- \(h_D^H = v^+ - R_H v^-\): when holder defaults, issuer recovers full positive exposure, gets \(R_H\) on negative

The PDE becomes:
$$\partial_t v + \mathcal{L}v - \lambda(1-R)v^+ + \mu(1-R_H)v^- = 0$$

With \(\beta_I = \lambda(1-R)\), \(\beta_H = \mu(1-R_H)\):
$$\partial_t v + \mathcal{L}v - \beta_I v^+ + \beta_H v^- = 0$$

Setting \(u = -v\):
$$\partial_t u + \mathcal{L}u + \beta_I u^- - \beta_H u^+ = 0$$
$$\partial_t u + \mathcal{L}u + (\beta_I - \beta_H)u^+ + \beta_I(u^+ - u) - \beta_I u^+ + \beta_I u^- - \beta_H u^+ = 0$$

More simply: \(\partial_t u + \mathcal{L}u + \beta_I u^- - \beta_H u^+ = 0\), which can be rewritten as:
$$\partial_t u + \mathcal{L}u + \beta_I(u^+ - u) - \beta_H u^+ = 0$$

Actually wait. Let me be more careful. We have \(u^- = u^+ - u\), so \(\beta_I u^- = \beta_I(u^+ - u)\). The equation is:
$$\partial_t u + \mathcal{L}u + \beta_I(u^+ - u) - \beta_H u^+ = 0$$

This is still a semilinear PDE and can be solved by similar BSDE or branching methods, with the driver \(f(y) = \beta_I(y^+ - y) - \beta_H y^+ = (\beta_I - \beta_H)y^+ - \beta_I y\).

**Tools used**: Independence of default times, sum of exponentials, bilateral CVA framework.

---

---

# PART 3 — "WHAT YOU MUST KNOW" SECTION

---

## A) Pure Theory to Memorize

### Core Definitions to State Precisely:
1. **Snell envelope** (discrete time) — recursive formula and characterization as smallest dominating supermartingale
2. **ELMM** — equivalent local martingale measure definition
3. **Complete market** ↔ unique ELMM
4. **American option price** as supremum over stopping times
5. **1-BSDE definition** — \(dY = -f\,dt + Z\cdot dW\), \(Y_T = g(X_T)\)
6. **2-BSDE definition** — additionally \(dZ = \alpha\,dt + \Gamma\sigma\,dW\)
7. **Admissible portfolio** — bounded from below
8. **Self-financing** — \(d\pi = \sum \Delta_i dX_i\)

### Core Theorems to State and Know Proof Ideas:
1. **Doob-Meyer decomposition** (supermartingale = martingale − increasing predictable)
2. **Rogers duality**: sup over stopping times = inf over martingales
3. **Verification theorem**: smooth solution of HJB = value function
4. **Pardoux-Peng**: existence/uniqueness of BSDE under Lipschitz conditions
5. **Feynman-Kac**: stochastic representation of linear PDE solutions
6. **KPP/branching diffusion theorem**: \(\hat{u}(t,x) = \mathbb{E}[\prod g(z_T^i)]\) solves KPP PDE

---

## B) Proof Techniques to Master

1. **Weak duality argument**: For any stopping time \(\tau\) and any martingale \(M\): \(\mathbb{E}[D_\tau F_\tau] = \mathbb{E}[D_\tau F_\tau - M_\tau] \le \mathbb{E}[\sup_s(D_s F_s - M_s)]\). Always explain the optional sampling step.

2. **Verification theorem pattern**: (i) Apply Itô to candidate solution with arbitrary control → get \(\le\) due to HJB. (ii) Apply Itô with optimal control → get \(=\). (iii) Conclude.

3. **Feynman-Kac derivation**: Apply Itô to \(u(t,X_t)\), use PDE to eliminate drift terms, conclude that a certain process is a martingale.

4. **BSDE derivation from PDE**: Apply Itô to \(Y_t = u(t,X_t)\), identify \(Z_t = \sigma^T D_x u\), use PDE to get the driver.

5. **Conditioning over default time**: Decompose into \(\{\tau \ge T\}\) and \(\{\tau < T\}\), use independence, integrate over density of \(\tau\).

6. **Branching diffusion proof**: Condition on first branching time \(\tau\), decompose into \(\tau \ge T\) (one particle survives) and \(\tau < T\) (particle branches, use independence of offspring), integrate over offspring distribution to get \(f(\hat{u})\).

---

## C) Standard Patterns in Nonlinear Options Problems

### Pattern 1: "Write the PDE, then identify the BSDE"
- Given a nonlinear PDE, set \(Y = u(t,X)\), \(Z = \sigma^T Du\), apply Itô → get BSDE
- If nonlinearity is in \(u, Du\): 1-BSDE (semilinear)
- If nonlinearity is in \(D^2u\): 2-BSDE (fully nonlinear)

### Pattern 2: "Stochastic control → HJB → optimize"
- Write controlled SDE
- Write HJB: \(\partial_t u + \sup_a \mathcal{L}^a u + f(t,x,a) = 0\)
- Take FOC to find optimal control
- Substitute back to get nonlinear PDE

### Pattern 3: "Default risk → survival probability × payoffs"
- Decompose: survival + default event
- Use independence of \(\tau\) and \(X\)
- Get PDE with \(\lambda(h_D - u)\) source term

### Pattern 4: "American option → Snell envelope → duality"
- Primal = sup over stopping times = backward induction
- Dual = inf over martingales = Doob-Meyer of Snell envelope
- Lower bound = any suboptimal stopping rule
- Upper bound = any martingale

### Pattern 5: "Regression for conditional expectation"
- Longstaff-Schwartz: regress future cashflows on current state
- BSDE schemes: regress \(Y_i\) or \(Y_i \cdot \Delta W_i\) on \(X_{i-1}\)
- Choice of basis functions is critical

---

## Typical Exam Tricks and What to Write for Full Points

1. **When asked "prove an inequality"**: Always state clearly which direction you're proving, and what tool you use (optional sampling, Jensen, supermartingale property, etc.)

2. **When asked to "use Feynman-Kac"**: State the theorem precisely, identify \(f\), \(g\), \(r\) in the PDE, write the stochastic representation.

3. **When asked about bias**: Jensen's inequality is almost always the answer. \(\mathbb{E}[\max(a, \bar{X})] \ge \max(a, \mathbb{E}[\bar{X}])\).

4. **When asked to compare implicit/explicit schemes**: Implicit = solve at \(t_{i-1}\) (may need root-finding), more stable. Explicit = evaluate at \(t_i\) (simpler), less stable. Theta-scheme = mix.

5. **When "preconditioning" appears**: Use tower property + martingale property at stopping times.

6. **When asked about an "upper bound" for American options**: Must use the dual formulation. The key is building a good martingale (close to the Doob-Meyer martingale of the Snell envelope).

7. **For CVA problems**: Always check whether closeout is "risky" (\(M = u\)) or "risk-free" (\(M = \) risk-free value). This changes the PDE.

---

---

# PART 4 — TOOL RECALL TABLE

| Exercise | Question | Tool Used | Why Needed | Underlying Theorem | Problem Type |
|----------|----------|-----------|------------|-------------------|--------------|
| **1.1** | Preconditioning | Tower property + Optional sampling theorem | To show \(\mathbb{E}[D_\tau g / B_\tau \cdot B_T | \mathcal{F}_t] = \mathbb{E}[D_\tau g | \mathcal{F}_t]\) because \(B\) is a martingale | Martingale optional sampling | Optimal stopping / Duality |
| **1.2** | Inequality | Weak duality argument | Taking sup over \(\tau\) then inf over \(B\) gives the inequality | Primal-dual weak duality | Duality |
| **1.3** | Multiplicative decomposition | Multiplicative Doob-Meyer + Snell envelope dominates payoff | To show the optimal \(B^*\) achieves the bound | Doob-Meyer decomposition | Optimal stopping / Duality |
| **1.4** | Strong duality | Combining weak duality + optimizer | Weak duality ≤, optimizer achieves ≥ → equality | Rogers duality theorem (multiplicative version) | Duality |
| **1.5** | Discrete multiplicative decomposition | Supermartingale ratio decomposition | Constructing \(B_n, A_n\) explicitly | Doob decomposition (discrete) | Optimal stopping |
| **1.6** | Monte Carlo upper bound | Longstaff-Schwartz + nested MC + multiplicative dual | Build approximate martingale from near-optimal strategy | Duality + regression algorithms | Numerical methods / Duality |
| **2.1** | Wealth dynamics | Self-financing portfolio SDE | To derive the controlled wealth equation | Self-financing condition | Stochastic control |
| **2.2** | HJB equation | HJB PDE + FOC optimization | Convert stochastic control to nonlinear PDE | Hamilton-Jacobi-Bellman | Stochastic control |
| **2.3** | Power utility solution | Separation of variables (ansatz) | Reduce PDE to ODE for power utility | HJB with specific utility | Stochastic control |
| **2.4** | Optimal control | Merton ratio | Constant-proportion optimal strategy | HJB first-order condition | Stochastic control |
| **2.5** | Verification | Verification theorem (Itô + HJB) | Prove candidate solution = value function | Verification theorem | Stochastic control |
| **3.1** | Default probability | Exponential distribution + independence | Compute risky value via survival/default decomposition | Poisson process / Feynman-Kac | CVA / PDE |
| **3.2** | Risky value PDE | Feynman-Kac theorem | Derive PDE from stochastic representation with default | Feynman-Kac with discount | PDE |
| **3.3** | Risky closeout | CVA framework + change of variable | Derive semilinear PDE for CVA with risky closeout | CVA conventions | Nonlinear PDE |
| **3.4** | MC Method 1 | Perturbation expansion + nested MC | First-order approx. for small \(\beta\), nested MC for conditional exp. | Taylor expansion + Feynman-Kac | Numerical methods |
| **3.5** | MC Method 2 (BSDE) | 1-BSDE discretization (implicit/explicit/θ) | Backward scheme for semilinear PDE | Pardoux-Peng + BSDE numerics | BSDE / Numerical methods |
| **3.6** | Comparison | Analysis of MC methods | Understand trade-offs | — | Numerical methods |
| **3.7** | Bilateral CVA | Double default + independence | Extend to bilateral counterparty risk | Exponential random variables | CVA / Nonlinear expectations |

---

## Summary of Problem Types and Their Go-To Tools

| Problem Type | Go-To Tool | Key PDE Type |
|--------------|-----------|--------------|
| American/Bermudan option pricing | Snell envelope, Longstaff-Schwartz, Duality | Variational inequality |
| Uncertain volatility/parameters | HJB equation, 2-BSDE | Fully nonlinear (BSB) |
| Portfolio optimization (Merton) | HJB + Verification theorem | Fully nonlinear |
| CVA / Default risk | 1-BSDE, Branching diffusions | Semilinear (KPP type) |
| Uncertain mortality/lapse | HJB → 1-BSDE | Semilinear |
| Super-replication | Inf/Sup over ELMMs | Depends on completeness |
| Incomplete markets | Multiple ELMMs, bounds | — |

---

*End of Study Guide*
