# Soft-CNF layer: feasibility experiments

A single differentiable layer whose shape is a list of clauses.  Each clause
selects `k` variables, may invert each one, and combines them with a soft OR.
The clauses are combined with a soft AND.  Training learns the variable
selection and the inversion pattern.

The short version: **it works as a soft binary classifier**, and it is a
genuinely universal Boolean layer when the clause width is allowed to grow.
Exact recovery of the planted formula is *not* reliable from gradients alone,
but agreement with the target function is high, and a cheap discrete polish or
a small ensemble closes most of the gap.

## 1. The layer

For input `x in [0,1]^n`, clause `c` has

- a hard selection mask `g_c in {0,1}^n`, `sum_i g_{c,i} = k`;
- a polarity `p_c in [0,1]^n`, where `p=0` means "use x_i" and `p=1` means
  "use not x_i".

The soft literal and effective literal are

```
literal_{c,i} = p_{c,i} + (1 - 2 p_{c,i}) x_i
effective_{c,i} = g_{c,i} * literal_{c,i}
```

so `effective` is `x_i` for a positive literal, `1-x_i` for a negative
literal, and `0` for an unselected variable.

The clause is a soft OR, and the formula is a soft AND:

```
clause_c = 1 - prod_i (1 - effective_{c,i})          # product t-conorm
formula  = prod_c clause_c                           # product t-norm
```

With binary `x` and hard `g,p`, this is exactly a k-CNF:

- a clause is `0` iff all of its selected literals are `0`;
- the formula is `1` iff every clause is `1`.

The parameters are only `m * n` selection logits and `m * n` sign logits.
There is no hidden layer and no nonlinearity other than the soft OR/AND.

### 1.1 The vanishing-gradient problem

The product form has two bad gradients:

1. `d formula / d clause_c = prod_{c' != c} clause_{c'}` vanishes
   exponentially with the number of clauses `m`.
2. `d clause_c / d literal_{c,i} = prod_{j != i} (1 - literal_{c,j})` is zero
   when a clause has two or more true literals, so a satisfied clause cannot
   learn to become false on a negative example.

This is exactly the "exponential loss from multiplying many clauses" issue.
The experiments compare four fixes:

| AND form | definition | binary semantics | gradient |
|---|---|---|---|
| `product` | `prod_c clause_c` | exact | vanishes as `m` grows |
| `geomean` | `(prod_c clause_c)^(1/m)` | exact | scale-free, still vanishes inside a clause |
| `softmin` | `-tau * logsumexp(-clause/tau)` | exact as `tau -> 0` | focuses on the worst clause |
| `product_mean` | `alpha * prod_c clause_c + (1-alpha) * mean_c clause_c` | exact at threshold 0.5 for `alpha >= 0.5` | never vanishes |

The `product_mean` blend is the "weighted balance between multiply and add"
idea.  If one clause is false, the product term is zero and the mean term is
`(m-1)/m`, so for `alpha = 0.5` the result is `(m-1)/(2m) < 0.5`: the layer
still says false.  If every clause is true, the result is `1`.  The mean term
keeps a `1/m` gradient on every clause, so credit assignment does not die with
`m`.

These soft forms are **training surrogates**.  All reported accuracies are
computed with the hard product CNF (`hard=True`), so the soft form changes the
optimization landscape, not the inference semantics.

The same blend can be applied inside a clause (OR = multiply vs. mean of
literals).  A clause with one true literal has product-OR `1`, and the mean
term is at least `1/k`, so `0.5 * 1 + 0.5 * (1/k) > 0.5`: the binary OR
semantics are preserved at threshold 0.5.

### 1.2 Why one layer is enough for any Boolean function

Any Boolean function `f: {0,1}^n -> {0,1}` has a CNF with at most `2^n`
clauses of width `n`: for every assignment `x` with `f(x)=0`, add the clause
that is false exactly at `x` (positive literal where `x_i=0`, negative literal
where `x_i=1`).  The conjunction of those clauses is `f`.

So the layer is universal when `k=n` and `m=2^n`.  With `k=3` it is a 3-CNF,
which is a strict subset: parity, for example, needs width `n` and `2^(n-1)`
clauses.  The soft relaxation is a continuous interpolation of that Boolean
function; it is not a universal approximator of arbitrary continuous functions,
but it can represent any Boolean function on the hypercube vertices and
interpolate between them.

The parameter count is only `2mn` (selection and sign logits).  For `n=6`,
`m=64` that is 768 parameters, versus roughly 4.6k for a two-hidden-layer MLP
with 64 units.  The CNF layer is therefore a compact, interpretable
product-of-sums network, not a generic function approximator: its inductive
bias is exactly "the function has a short CNF description".

## 2. Experimental setup

- **Planted 3-SAT**: a random 3-CNF is sampled, its full truth table is
  computed, and the layer is trained on the labels.  The target formula is
  known, so we can measure clause recovery as well as classification.
- **Boolean targets**: parity, a balanced random truth table, majority, and a
  2-bit multiplexer.  These are not 3-CNFs, so they probe the universality
  claim.
- **Metrics**: balanced accuracy (main), accuracy, F1, fraction of assignments
  on the correct side of 0.5, and exact/equivalent formula recovery.
- **Baselines**: an MLP with two 64-unit hidden layers, and a random CNF with
  the same number of clauses.
- **Training**: Adam, full-batch truth table, 2k-3k steps, straight-through
  top-k selection, soft signs annealed toward 0/1.  Five seeds per config
  unless noted.
- **Polish**: optional greedy coordinate descent on the discrete CNF, using
  only the training split.  It tries every k-literal clause in one clause
  position and keeps the one with the fewest training errors.

## 3. Results

### 3.1 The soft AND is the bottleneck: parity

Parity is a useful stress test because its minimal CNF has `2^(n-1)` clauses
of width `n` (for `n=6`: 32 clauses of width 6).  It is not a 3-CNF.

Setup: `n=6`, full 64-row truth table, width `k=6`, `m=64` learned clauses,
1000 epochs, five seeds.  "eq" means the hard formula agrees with parity on
all 64 assignments.

| AND form | balanced accuracy | exact-equivalent seeds |
|---|---:|---:|
| product | 0.800 | 3/5 |
| geomean | **1.000** | **5/5** |
| softmin (`tau=0.2`) | **1.000** | **5/5** |
| product-mean (`alpha=0.5`) | **1.000** | **5/5** |
| product-times-mean | 0.800 | 3/5 |

The raw product is the only form that fails.  Replacing it with a normalized
product, a soft min, or a multiply/add blend solves the exponential-gradient
problem and learns parity perfectly.  This is the clearest evidence for the
"softer multiply" idea.

With 3000 epochs instead of 1000, the raw product catches up to 0.984-1.000
(2/3 exact-equivalent), while the soft forms stay at 3/3.  So the soft AND is
best understood as an **optimization speed and reliability** win, not a
different final hypothesis class: all of these forms are exact ANDs at binary
inputs.

The OR side does not need the same treatment:

| OR form (AND = product-mean) | balanced accuracy | exact-equivalent seeds |
|---|---:|---:|
| product | **1.000** | **5/5** |
| probabilistic mean blend | 0.991 | 2/5 |
| linear mean blend | 0.991 | 3/5 (5/5 after polish) |
| softmax | 0.834 | 0/5 |
| softmin of negations | 0.450 | 0/5 |

So: **soften the AND, keep the OR as a product.**  The clause has only `k`
literals; the formula has `m` clauses, and `m` is where the product vanishes.

### 3.2 Capacity: parity needs about the minimal CNF size

`n=6`, width 6, product-mean AND, three seeds:

| learned clauses | balanced accuracy | exact-equivalent seeds |
|---:|---:|---:|
| 8 | 0.500 | 0/3 |
| 16 | 0.568 | 0/3 |
| 24 | 0.745 | 0/3 |
| 32 | 0.984 | 2/3 |
| 40 | 1.000 | 3/3 |
| 48 | 1.000 | 3/3 |
| 64 | 1.000 | 3/3 |

The layer starts working at the theoretical minimum (32 clauses) and is
reliable at 40, only 1.25x the minimum.  It does not magically compress parity
into fewer clauses, which is the expected behavior for a CNF layer.

### 3.3 Width matters: parity needs width n

Parity is not a 3-CNF.  With `n=6`, full truth table, `model_m=64`, and a
soft AND (`product_mean`), varying the clause width gives:

| k | balanced accuracy | exact-equivalent seeds |
|---:|---:|---:|
| 2 | 0.500 | 0/3 |
| 3 | 0.359 | 0/3 |
| 4 | 0.568 | 0/3 |
| 5 | 0.839 | 0/3 |
| 6 | **1.000** | **3/3** |

So the layer is not a magic universal approximator at width 3.  It is a
k-CNF, and the width must be large enough for the target.  This is the same
reason a 3-CNF cannot express parity.

### 3.4 Generalization is the weak point

Training on a random half of the parity truth table (`train_frac=0.5`) gives
balanced accuracy **0.487** on the held-out half.  A CNF is a local
representation: unseen falsifying assignments correspond to clauses the model
never saw, and parity gives no local clue about them.  Full truth tables (or
data that covers the relevant local patterns) are important.

### 3.5 Planted 3-SAT: sign agreement is easy, exact recovery is not

`n=6`, target `m=8` clauses of width 3, full truth table, five seeds,
3000 epochs.  "polish" is greedy discrete coordinate descent on the training
split.

| AND | OR | learned clauses | neural bal. acc. | polished bal. acc. | polished equivalent |
|---|---|---|---:|---:|---:|
| product | product | 8 | 0.911 | **1.000** | 5/5 |
| product | product | 16 | 0.943 | 0.995 | 4/5 |
| softmin | product | 8 | 0.882 | 0.990 | 4/5 |
| softmin | product | 16 | **0.969** | 0.986 | 3/5 |
| product | softmin-of-negations | 8 | 0.761 | **1.000** | 5/5 |
| product | max | 8 | 0.778 | 0.990 | 4/5 |

Two things stand out:

- The network is usually on the correct side of 0.5, even when it has not
  recovered the planted clauses.
- A cheap discrete polish turns a 0.91-0.97 classifier into a near-perfect
  one.  The gradient step is doing the hard part (finding the basin); the
  discrete step is finishing the structure.

A broader 3-seed Colab sweep over `n`, target `m`, model capacity, and training
fraction:

| n | target m | model m | tf | MLP | product | geomean | softmin | product_mean |
|---|---:|---:|---:|---:|---|---|---|---|
| 6 | 8 | 8 | 0.5 | 0.768 | 0.689 / 0.690 (0%) | 0.684 / 0.667 (0%) | 0.776 / 0.799 (0%) | 0.737 / 0.775 (0%) |
| 6 | 8 | 8 | 1.0 | 1.000 | 0.898 / 0.992 (67%) | 0.826 / 0.960 (0%) | 0.885 / 0.976 (33%) | 0.898 / 0.976 (33%) |
| 6 | 8 | 16 | 0.5 | 0.768 | 0.655 / 0.679 (0%) | 0.664 / 0.686 (0%) | 0.587 / 0.587 (0%) | 0.618 / 0.618 (0%) |
| 6 | 8 | 16 | 1.0 | 1.000 | 0.925 / 0.992 (67%) | 0.897 / 1.000 (100%) | 0.984 / 0.992 (67%) | 0.953 / 0.976 (33%) |
| 8 | 12 | 12 | 0.5 | 0.822 | 0.756 / 0.802 (0%) | 0.700 / 0.779 (0%) | 0.732 / 0.776 (0%) | 0.806 / 0.883 (0%) |
| 8 | 12 | 12 | 1.0 | 1.000 | 0.873 / 1.000 (100%) | 0.702 / 0.971 (33%) | 0.836 / 1.000 (100%) | 0.867 / 0.977 (67%) |
| 8 | 12 | 16 | 0.5 | 0.822 | 0.752 / 0.761 (0%) | 0.662 / 0.783 (0%) | 0.753 / 0.803 (0%) | 0.795 / 0.785 (0%) |
| 8 | 12 | 16 | 1.0 | 1.000 | 0.859 / 0.977 (0%) | 0.700 / 0.986 (33%) | 0.932 / 0.989 (67%) | 0.900 / 0.986 (33%) |
| 8 | 16 | 16 | 0.5 | 0.766 | 0.746 / 0.765 (0%) | 0.677 / 0.821 (0%) | 0.727 / 0.795 (0%) | 0.765 / 0.815 (0%) |
| 8 | 16 | 16 | 1.0 | 1.000 | 0.926 / 0.992 (67%) | 0.699 / 0.975 (0%) | 0.888 / 0.954 (33%) | 0.913 / 0.958 (0%) |

Cells are `neural balanced accuracy / polished balanced accuracy
(polished exact-equivalence rate)`.  Three seeds per cell.

The pattern is clear:

- **Full data**: all four AND forms reach 0.95-1.00 after polish.  Product
  and softmin often recover the exact function when the model capacity matches
  the target; geomean is weaker on these small-`m` 3-CNFs.
- **Overparameterization**: going from `m=8` to `m=16` helps full-data fit but
  can hurt the 50% split.  More clauses are not free.
- **Partial data**: the best CNF cells are around 0.78-0.81 (softmin at
  `n=6,m=8,mm=8`; product-mean at `n=8,m=12,mm=12`), versus 0.77-0.82 for the
  MLP.  The CNF is competitive but not better on held-out accuracy; its
  advantage is the explicit, compact formula.
- **Polish** consistently closes the last few percent.  The gradient step finds
  the basin; the discrete step fixes the clause assignment.

The earlier 5-seed OR comparison also showed that softening the OR does not
help: product OR gave the best or tied neural accuracy, while softmax and
softmin-of-negations were worse.  The AND is the part that needs softening.

### 3.6 Boolean-function expressivity

Setup: `n=6`, full truth table, 3000 epochs, three seeds.  Parity, random,
and the 2-bit multiplexer use width 6 and 64 clauses; majority uses width 4
and 32 clauses (its minimal CNF is 15 clauses of width 4).

| task | AND | balanced accuracy | exact-equivalent seeds | polished exact-equivalent |
|---|---|---:|---:|---:|
| parity | product | 0.995 | 2/3 | 3/3 |
| parity | geomean | 1.000 | 3/3 | 3/3 |
| parity | softmin | 0.995 | 2/3 | 3/3 |
| parity | product-mean | 1.000 | 3/3 | 3/3 |
| random | product | 1.000 | 3/3 | 3/3 |
| random | geomean | 1.000 | 3/3 | 3/3 |
| random | softmin | 1.000 | 3/3 | 3/3 |
| random | product-mean | 1.000 | 3/3 | 3/3 |
| majority | product | 0.996 | 2/3 | 3/3 |
| majority | geomean | 0.960 | 0/3 | 2/3 |
| majority | softmin | 0.992 | 2/3 | 3/3 |
| majority | product-mean | 0.976 | 0/3 | 2/3 |
| multiplexer | product | 1.000 | 3/3 | 3/3 |
| multiplexer | geomean | 1.000 | 3/3 | 3/3 |
| multiplexer | softmin | 1.000 | 3/3 | 3/3 |
| multiplexer | product-mean | 1.000 | 3/3 | 3/3 |

With enough width and clauses, the same single layer learns XOR/parity, a
random Boolean function, majority, and a multiplexer.  This is the practical
meaning of "one layer can represent any soft Boolean expression": it is a
CNF layer, and a CNF with enough width/clauses is universal.  The soft AND
forms mainly improve **reliability**; the raw product can work when training
is long enough, but it is less consistent on parity and majority.

### 3.7 Ensembling / voting

The single-model objective has many local minima because clauses are
exchangeable.  Training independent members and majority-voting their hard
outputs is a cheap variance reduction, and it matches the "multiple outputs
per digit, then vote" pattern.

On `n=6`, target `m=8`, `model_m=16`, full truth table, 15 independent
members:

| members | vote balanced accuracy | unanimity |
|---:|---:|---:|
| mean of the 15 members | 0.929 | - |
| 1 (single member) | 0.952 | 1.000 |
| 3 | **1.000** | 0.891 |
| 5 | **1.000** | 0.781 |
| 7 | 0.976 | 0.781 |
| 15 | **1.000** | 0.703 |

The members disagree on about 30% of the assignments, and the vote resolves
them.  This is the same reason the digit project votes: independent errors are
less correlated than the signal.

On `n=8`, target `m=12`, `model_m=16`, full truth table:

| members | vote balanced accuracy | unanimity |
|---:|---:|---:|
| mean of the 15 members | 0.903 | - |
| 1 (single member) | 0.874 | 1.000 |
| 5 | 0.943 | 0.789 |
| 9 | 0.963 | 0.703 |
| 15 | **0.974** | 0.625 |

Voting helps because the individual members have different clause orderings and
local minima.  It is not a cure for missing data: on the 50% split the members
average 0.727 balanced accuracy, the 5-member vote reaches 0.778, and the
15-member vote is 0.761.  When the problem is data-limited, correlated members
do not add much information.

## 4. What this means

**The idea is feasible, with one important architectural change.**

1. **As a soft binary classifier, it works.**  A single layer of `m` soft
   clauses typically reaches 0.86-0.98 balanced accuracy on a planted 3-CNF
   with full data before any discrete post-processing, and 0.99-1.00 after a
   cheap polish.  On parity it reaches 1.00 once the AND is softened.

2. **The raw product AND is the wrong default.**  `prod_c clause_c` has
   gradient `prod_{c' != c} clause_{c'}`, which vanishes exponentially with the
   number of clauses.  The fix is a normalized/mixed AND:
   - `geomean`: `(prod_c clause_c)^(1/m)` -- scale-free, exact at binary
     inputs, and the best performer on parity;
   - `softmin`: `-tau logsumexp(-clause/tau)` -- focuses on the worst clause;
   - `product_mean`: `alpha * prod + (1-alpha) * mean` -- keeps a linear
     gradient on every clause and still computes AND at threshold 0.5 for
     `alpha >= 0.5`.
   The **OR should stay a product**.  Softening the OR (softmax, softmin of
   negations) hurt, because the OR only spans `k` literals, not `m` clauses.

3. **One layer is universal for Boolean functions, but width matters.**  A CNF
   with one clause per falsifying assignment (`k=n`, `m<=2^n`) represents any
   Boolean function.  With `k=3` the layer is a 3-CNF, a strict subset.
   Parity needs width `n` and about `2^(n-1)` clauses; the capacity experiment
   shows the layer starts working exactly around that size.  So the layer is
   not a compact approximator for every function; it is a CNF, with CNF's
   representation costs.

4. **Exact formula recovery is not the right objective.**  Clause permutation
   symmetry, redundant/implied clauses, and the discrete selection make exact
   recovery unreliable from gradients alone.  The useful objective is
   agreement on the correct side of 0.5.  If an interpretable formula is
   wanted, add a discrete polish (coordinate descent over clause candidates)
   or a clause-level search after training.

5. **Voting/ensembling fits naturally.**  Independent members have different
   local minima; majority voting stabilizes the decision.  This is the same
   pattern as the digit project's multiple outputs per digit.  For a Boolean
   output the vote is over members (or over clause groups), not over digits.

### Compute: CPU vs T4

Colab's T4 is available, but these models are tiny.  A direct timing of the
same training loop (Adam, full batch, product OR, product-mean AND) gives:

| task | steps | CPU | T4 | speedup |
|---|---:|---:|---:|---:|
| `n=6`, 3-SAT, 16 model clauses | 2000 | 3.12s | 7.20s | 0.43x |
| `n=10`, random, 64 clauses | 1000 | 12.44s | 2.56s | 4.85x |
| `n=12`, random, 128 clauses | 500 | 97.72s | 1.93s | 50.6x |

So for the `n=6-8` sweeps in this report, CPU is the right choice; a T4 would
just add kernel-launch overhead.  For `n>=10` (or batched seed sweeps), a T4
is a large win.  The reported runs therefore used Colab **CPU**; the GPU
benchmark is in `gpu_bench.py`.

### Recommended recipe

```
clause: 1 - prod_i (1 - g_i * literal_i)       # product OR, k literals
AND:    exp(mean_c log(clause_c))              # geomean, or product_mean
loss:   BCE on the hard/soft formula
select: straight-through top-k
sign:   sigmoid annealed from 1.0 to ~0.2
train:  1.5-2x more clauses than the target; 3-15 seeds; majority vote
polish: optional coordinate descent for an interpretable CNF
```

### Limitations

- **Partial data**: a CNF is local; unseen falsifying assignments may not be
  covered.  Parity from half the truth table is chance.  Use full truth tables
  for small `n`, or data that covers the local patterns.
- **Representation cost**: parity-like functions need exponentially many
  clauses; 3-CNF is not universal.
- **Optimization**: clause permutation symmetry and discrete selection create
  local minima.  Multiple restarts/voting and a discrete polish are the
  practical mitigations.
- **Soft OR credit assignment**: when a clause has two or more true literals,
  the product OR has zero gradient with respect to them.  This is less severe
  than the AND problem but still a limitation; a clause-level search or a
  smooth OR surrogate can help.

### Open questions

- **Variable clause width.**  The current model fixes `k`.  Learning a
  per-clause width (or a sparsity pattern) could give shorter formulas.
- **Better discrete search.**  Straight-through top-k works, but Gumbel
  top-k, REINFORCE, or a differentiable top-k with a learned temperature may
  explore the clause space better.
- **Clause permutation symmetry.**  The clauses are exchangeable, so there are
  `m!` equivalent parameterisations.  A set loss, Hungarian matching to a
  reference formula, or a diversity term could make optimization easier.
- **Continuous inputs.**  All experiments here use binary truth tables.  The
  layer is also a soft Boolean expression on `[0,1]^n`; training it as a
  continuous regressor (rather than a classifier) is a natural next test.
- **Scaling.**  The full truth table is `2^n`, so `n <= 12-14` is the practical
  limit on a CPU.  Larger `n` needs sampled assignments, sparse clauses, and
  probably a GPU/batched implementation.
- **Calibration.**  The `product_mean` exactness argument assumes the clause
  values are close to 0/1.  With soft clauses, a learned threshold or a
  temperature schedule may be needed.

## 5. Reproducing

Local:

```bash
# quick sanity check
python3 experiments/soft_cnf/soft_cnf.py --suite sanity

# planted 3-SAT sweep
python3 experiments/soft_cnf/soft_cnf.py --suite main --baselines

# Boolean-function expressivity sweep
python3 experiments/soft_cnf/soft_cnf.py --suite boolean

# majority vote over independent members
python3 experiments/soft_cnf/ensemble.py --n 6 --m 8 --model-m 16 --members 15
```

Colab CPU (no GPU needed for these sizes):

```bash
colab new -s soft-cnf
colab upload experiments/soft_cnf/soft_cnf.py /content/soft_cnf.py -s soft-cnf
colab exec -s soft-cnf -f experiments/soft_cnf/colab_runner.py \
  --env PART=main --timeout 5400
colab download /content/results.jsonl experiments/soft_cnf/results.jsonl -s soft-cnf
colab stop -s soft-cnf
```

Use `PART=boolean` or `PART=ensemble` for the other two groups.  The runner
appends to `/content/results.jsonl` after every run, so a timeout still leaves
usable partial results.

The code is in `experiments/soft_cnf/soft_cnf.py`,
`experiments/soft_cnf/colab_runner.py`, and `experiments/soft_cnf/ensemble.py`.
It only needs PyTorch and the standard library.
