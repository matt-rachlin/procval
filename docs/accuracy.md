---
generated_by: Claude Opus 5.5 (claude-opus-5-5)
---
# Accuracy checks

Each check below names its command; the output shown is a real run on 2026-12-01 (Python
3.13.14, uv 0.11.21, the versions pinned in `uv.lock`). Not regulatory advice.

Rule for every test: the expected value comes from a closed form derived in the test's
docstring, an independent computation, a seeded Monte Carlo run with its tolerance stated, or a
published number that can be fetched from the cited URL. Where a published table was consulted
the URL is given; nothing is quoted from memory.

## What each test compares against

| Area | Test file | Expected values come from |
|---|---|---|
| Chart constants | `tests/test_constants.py` | Fetchable tables: University of York control-chart factors ([PDF](https://www.york.ac.uk/depts/maths/histstat/tables/controlfactors.pdf)), NIST/SEMATECH e-Handbook 6.3.2.1 ([page](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc321.htm)) and Wikipedia's c4 table, n = 2..10; closed forms for n = 2 and 3; seeded Monte Carlo |
| Chart limits | `tests/test_charts.py` | Closed forms derived in each test from the chart formulas; seeded false-alarm Monte Carlo against 2(1 - Phi(3)) |
| Run rules | `tests/test_rules.py` | Hand-built sequences from the rule definitions (Western Electric 1956; Nelson 1984); seeded Monte Carlo rates against closed forms |
| Capability | `tests/test_capability.py` | Closed forms (including a range-based Cp with subgroups of two, where Rbar / d2 = sqrt(pi) exactly); chi-square(2) closed-form quantiles; seeded interval-coverage Monte Carlo; hypothesis properties (Cpk <= Cp, Ppk <= Pp, Cpm <= Pp) |
| Gauge R&R | `tests/test_msa.py` | Hand-derived ANOVA table and components for a 2 x 2 x 2 study; average-and-range closed form using d2(2)**2 = 4/pi and d3(2)**2 = 2 - 4/pi; sums of squares against independent least-squares fits (`numpy.linalg.lstsq`) of nested dummy-variable models; seeded Monte Carlo recovery of known variance components; hypothesis properties (location and scale invariance) |
| Kappa | `tests/test_msa.py` | Hand-derived Cohen and Fleiss examples; Fleiss = Cohen with equal marginals; seeded Monte Carlo check of the Fleiss-Nee-Landis null standard error |
| Sampling | `tests/test_sampling.py` | Binomial and hypergeometric closed forms; lot defectives rounded half up, by hand; plan search against exhaustive search over (n, c); success-run closed form; Clopper-Pearson closed form at f = 0; hypothesis properties (OC curve falls with p, n rises with confidence and reliability) |
| Tolerance factors | `tests/test_sampling.py` | Seeded Monte Carlo coverage; Howe's approximation as printed in the NIST/SEMATECH e-Handbook, Section 7.2.6.3 ([page](https://www.itl.nist.gov/div898/handbook/prc/section2/prc263.htm)); large-n limit |
| Validation reports | `tests/test_validation.py` | Hand-derived verdicts for every rule; every rule key and value type checked at load (impossible evidence such as `failures: -3` is refused); per-file SHA-256 recomputed with `hashlib`; byte-identical output across runs |
| Input checks | `tests/test_errors.py`, `tests/test_cli_and_examples.py` | Each public function's documented refusals; every load or usage error exits 2 on the command line |
| CLI and examples | `tests/test_cli_and_examples.py` | Byte-for-byte regeneration of the seeded example data; recovery of the generating truth |

## Constants computed from first principles

```bash
uv run python -c "
from procval.control import chart_constants as cc
print(' n      d2      d3      c4      A2      D3      D4      A3      B3      B4')
for n in range(2, 11):
    k = cc(n)
    print(f'{n:2d} ' + ' '.join(f'{v:7.4f}' for v in (k.d2, k.d3, k.c4, k.A2, k.D3, k.D4, k.A3, k.B3, k.B4)))
"
```

```text
 n      d2      d3      c4      A2      D3      D4      A3      B3      B4
 2  1.1284  0.8525  0.7979  1.8800  0.0000  3.2665  2.6587  0.0000  3.2665
 3  1.6926  0.8884  0.8862  1.0233  0.0000  2.5746  1.9544  0.0000  2.5682
 4  2.0588  0.8798  0.9213  0.7286  0.0000  2.2821  1.6281  0.0000  2.2660
 5  2.3259  0.8641  0.9400  0.5768  0.0000  2.1145  1.4273  0.0000  2.0890
 6  2.5344  0.8480  0.9515  0.4832  0.0000  2.0038  1.2871  0.0304  1.9696
 7  2.7044  0.8332  0.9594  0.4193  0.0757  1.9243  1.1819  0.1177  1.8823
 8  2.8472  0.8198  0.9650  0.3725  0.1362  1.8638  1.0991  0.1851  1.8149
 9  2.9700  0.8078  0.9693  0.3367  0.1840  1.8160  1.0317  0.2391  1.7609
10  3.0775  0.7971  0.9727  0.3083  0.2230  1.7770  0.9754  0.2837  1.7163
```

Every value is within one unit in the last printed place of the York and NIST tables (the
tables differ from each other by one unit in a few entries derived from rounded d2 and d3, for
example D4(2): York 3.266, NIST 3.267, exact 3.2665). One known difference: a printed
E2 = 2.660 is 3 / 1.128 from the rounded d2; the exact value is 3 sqrt(pi) / 2 = 2.6587, which
the test asserts.

An earlier version of this page and of `tests/test_capability.py` quoted a textbook worked
example from memory. It could not be checked against a fetchable source, so it was replaced by
a closed-form case.

## Interval coverage

procval gives confidence intervals only for the indices built on the sample standard deviation
(Pp, Ppk, Cpm). The test `test_interval_coverage_monte_carlo` checks them at n = 60:

```bash
uv run python -c "
import sys; sys.path.insert(0, 'tests')
from test_capability import _coverage
pp, ppk, cpm = _coverage(60, 4000, 2024)
print(f'coverage of nominal 95% intervals, n=60, 4000 samples, seed 2024: Pp {pp:.4f}  Ppk {ppk:.4f}  Cpm {cpm:.4f}')
"
```

```text
coverage of nominal 95% intervals, n=60, 4000 samples, seed 2024: Pp 0.9470  Ppk 0.9510  Cpm 0.9447
```

The binomial standard error at 4000 samples is 0.0034, so all three are within two standard
errors of 0.95 (interpretation of the run above).

Why Cp and Cpk have no interval: the same chi-square (Cp) and Bissell (Cpk) formulas applied
to a within sigma under-cover. Columns marked `*` are those formulas on the within sigma, which
procval no longer offers; the others are what it reports. Population N(0, 1), specs -3 and 4,
Cpm target at the midpoint 0.5:

```bash
uv run python -c "
import math, numpy as np
from procval.capability import cp, cp_interval, cpk, cpk_interval, cpm, cpm_interval, sigma_overall, sigma_within
rng = np.random.default_rng(20261201); reps = 20000
LSL, USL, T = -3.0, 4.0, 0.5            # N(0, 1): true Cp = Pp = 7/6, Cpk = Ppk = 1
true = {'Cp': 7/6, 'Cpk': 1.0, 'Pp': 7/6, 'Ppk': 1.0, 'Cpm': 7 / (6 * math.sqrt(1.25))}
print('coverage of nominal 95% intervals, 20000 samples each, seed 20261201')
print('  n  sub  within sigma    Cp*     Cpk*    Pp      Ppk     Cpm')
for n, sub in [(30, 1), (100, 1), (30, 5), (125, 5), (200, 5)]:
    hit = dict.fromkeys(true, 0)
    for _ in range(reps):
        y = rng.standard_normal(n); sw, so, m = sigma_within(y, sub), sigma_overall(y), float(y.mean())
        ivs = {'Cp': cp_interval(cp(LSL, USL, sw), n), 'Cpk': cpk_interval(cpk(m, sw, LSL, USL), n),
               'Pp': cp_interval(cp(LSL, USL, so), n), 'Ppk': cpk_interval(cpk(m, so, LSL, USL), n),
               'Cpm': cpm_interval(cpm(LSL, USL, m, so, T), n, m, so, T)}
        for k, ci in ivs.items(): hit[k] += ci.lower <= true[k] <= ci.upper
    name = 'MRbar/d2' if sub == 1 else 'Rbar/d2'
    print(f'{n:3d} {sub:4d}  {name:<12}' + ''.join(f'{hit[k] / reps:8.4f}' for k in true))
"
```

```text
coverage of nominal 95% intervals, 20000 samples each, seed 20261201
  n  sub  within sigma    Cp*     Cpk*    Pp      Ppk     Cpm
 30    1  MRbar/d2      0.8756  0.8927  0.9510  0.9518  0.9435
100    1  MRbar/d2      0.8721  0.8857  0.9489  0.9476  0.9474
 30    5  Rbar/d2       0.9073  0.9184  0.9499  0.9516  0.9434
125    5  Rbar/d2       0.9078  0.9142  0.9502  0.9511  0.9495
200    5  Rbar/d2       0.9078  0.9155  0.9476  0.9488  0.9498
```

At 20000 samples the binomial standard error is 0.0015. The within-sigma intervals cover 0.87
to 0.92, far below 0.95, at every size tried; Pp, Ppk and Cpm are within 0.007 of 0.95
(interpretation of the run above). The chi-square interval assumes `(n - 1) s**2 / sigma**2`
is chi-square with `n - 1` degrees of freedom, which holds for the sample standard deviation
but not for MRbar/d2 or Rbar/d2 (opinion on the cause, consistent with the run: the moving
range uses overlapping pairs and the subgroup ranges carry fewer effective degrees of freedom).
`test_within_sigma_chi_square_interval_undercovers` repeats the n = 30 individuals case at
4000 samples.

Cpm accepts only the midpoint target. With a target off the midpoint the symmetric form
`(USL - LSL) / (6 tau)` overstates capability (specs 0 and 10, mean = target = 9, sigma 1
gives 1.667 although the target is one sigma from the USL); the form for an asymmetric target
was not verified against a fetchable source (the NIST/SEMATECH e-Handbook, section 6.1.6,
[page](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm), gives only the
symmetric form), so procval refuses it (`test_cpm_refuses_a_target_off_the_midpoint`).

## Run rules on dispersion charts

The zone and run rules assume a roughly symmetric plotted statistic. The range and moving
range are skewed, and moving ranges overlap, so `procval chart` applies only test 1 to the R,
S and MR charts unless `--dispersion-rules all` is given. Fraction of in-control series that
signal anywhere, I-MR on 200 points and Xbar-R on 100 subgroups of 5, limits from all points:

```bash
uv run python -c "
import numpy as np
from procval.control import WESTERN_ELECTRIC_RULES as WE, apply_rules, imr_chart, xbar_r_chart
rng = np.random.default_rng(20261201); reps = 4000
cnt = {(c, r): 0 for c in ('I', 'MR', 'Xbar', 'R') for r in ('all', 'test1')}
for _ in range(reps):
    for ch in (*imr_chart(rng.standard_normal(200)), *xbar_r_chart(rng.standard_normal((100, 5)))):
        for label, rules in (('all', WE), ('test1', {'WE1': WE['WE1']})):
            cnt[(ch.name, label)] += any(apply_rules(rules, ch.values, ch.center, ch.sigma).values())
print('fraction of 4000 in-control series with any signal (seed 20261201)')
print('chart  WE1-WE4  WE1 only')
for c in ('I', 'MR', 'Xbar', 'R'):
    print(f'{c:<5}{cnt[(c, \"all\")] / reps:9.3f}{cnt[(c, \"test1\")] / reps:10.3f}')
"
```

```text
fraction of 4000 in-control series with any signal (seed 20261201)
chart  WE1-WE4  WE1 only
I        0.867     0.421
MR       0.996     0.827
Xbar     0.626     0.238
R        0.702     0.364
```

Dropping tests 2 to 4 cuts the MR rate from 0.996 to 0.827 and the R rate from 0.702 to 0.364
(reading of the run above). For the I and Xbar charts test 1 alone gives 0.421 and 0.238,
close to the `1 - (1 - 0.0027)**k` expected for k independent points (0.42 for 200, 0.24
for 100). On the MR chart test 1 alone still signals in most 200-point series: the MR
upper limit `D4 * MRbar` cuts a skewed distribution, so its per-point false-alarm rate is
well above 0.0027 (interpretation; not measured per point here). This is stated in the README
limitations.

## Gauge R&R: recovery of known variance components

3000 simulated studies of 10 parts x 3 operators x 3 trials from the random-effects model
with variances part 1.0, operator 0.09, interaction 0.0225 and repeatability 0.04 (seed
20261201, the same run as `test_anova_recovers_known_components_monte_carlo`). The ANOVA
estimators with the interaction kept are unbiased before negative values are set to zero, so
the mean of each untruncated estimate must sit within four standard errors of the truth.

```bash
uv run python -c "
import math, numpy as np, sys; sys.path.insert(0, 'tests')
from test_msa import TRUTH, _simulate
from procval.msa import grr_anova
rng = np.random.default_rng(20261201); reps = 3000
raw = {k: [] for k in TRUTH}
for _ in range(reps):
    res = grr_anova(_simulate(rng, 10, 3, 3), interaction='include')
    for k in TRUTH: raw[k].append(res.raw[k])
print('component       truth     mean of 3000   4 SE')
for k, t in TRUTH.items():
    a = np.array(raw[k]); se = a.std(ddof=1) / math.sqrt(reps)
    print(f'{k:<14}{t:>8.4f}{a.mean():>15.4f}{4*se:>9.4f}')
"
```

```text
component       truth     mean of 3000   4 SE
part            1.0000         0.9906   0.0339
operator        0.0900         0.0902   0.0069
interaction     0.0225         0.0223   0.0009
repeatability   0.0400         0.0404   0.0005
```

Every component is recovered within four standard errors (reading of the run above). The
average-and-range estimators are checked the same way in
`test_average_range_expectations_monte_carlo` against their own expectations
(`E[EV**2] = s2_e`, `E[AV**2] = s2_O + s2_PO / p`, `E[PV**2] = s2_P + s2_PO / o + s2_e / (o r)`,
derived in the test); `PV**2` is not an unbiased estimate of the part variance, which the
docstring states.

Pooling convention: with `interaction="auto"` (the default) the part-by-operator term is kept
when its F test gives p <= 0.25 and pooled into repeatability otherwise. The value 0.25 is a
convention the author chose, stated in `procval.msa.ALPHA_TO_REMOVE` and printed in every
`procval grr` run. It is not derived here and no fetchable source for it has been checked, so
none is cited; `--alpha-to-remove` and `--interaction` override it.

## Kappa: null standard error

4000 tables of 60 items rated by 4 raters at random (category probabilities 0.5, 0.3, 0.2,
seed 5), so true kappa is 0:

```bash
uv run python -c "
import numpy as np
from procval.msa import fleiss_kappa
rng = np.random.default_rng(5); probs = np.array([0.5, 0.3, 0.2])
k, se = [], []
for _ in range(4000):
    r = fleiss_kappa(rng.multinomial(4, probs, size=60)); k.append(r.kappa); se.append(r.se0)
print(f'mean kappa {np.mean(k):+.4f}; sd of kappa {np.std(k, ddof=1):.4f}; mean null SE {np.mean(se):.4f}')
"
```

```text
mean kappa -0.0042; sd of kappa 0.0383; mean null SE 0.0385
```

The spread of kappa matches the Fleiss-Nee-Landis null standard error within 1 % here; the
test allows 5 % (interpretation of the run above).

## Sampling plans

Each plan below is also found by exhaustive search over every (n, c) with n < 2000 in
`test_plan_search_matches_brute_force`.

```bash
uv run python -c "
from procval.sampling import single_sampling_plan
for a, r, al, be in [(0.01, 0.05, 0.05, 0.10), (0.02, 0.10, 0.05, 0.10), (0.005, 0.04, 0.05, 0.05)]:
    p = single_sampling_plan(a, r, al, be)
    print(f'AQL {a:<6} RQL {r:<5} alpha {al} beta {be:<5}: n {p.n:4d} c {p.c}  Pa(AQL) {p.pa_aql:.4f}  Pa(RQL) {p.pa_rql:.4f}')
"
```

```text
AQL 0.01   RQL 0.05  alpha 0.05 beta 0.1  : n  132 c 3  Pa(AQL) 0.9557  Pa(RQL) 0.0992
AQL 0.02   RQL 0.1   alpha 0.05 beta 0.1  : n   65 c 3  Pa(AQL) 0.9586  Pa(RQL) 0.0996
AQL 0.005  RQL 0.04  alpha 0.05 beta 0.05 : n  156 c 2  Pa(AQL) 0.9558  Pa(RQL) 0.0489
```

## Tolerance factors

Exact factors: one-sided from the noncentral t (NIST e-Handbook 7.2.6.3), two-sided by
numerical integration (derivation in `procval.sampling.k_two_sided`). Coverage by seeded Monte
Carlo, then the comparison with Howe's approximation, which NIST describes as approximate:

```bash
uv run python -c "
import math, numpy as np
from scipy import stats
from procval.sampling import k_one_sided, k_two_sided

print(' n      k1      k2   coverage(k1) coverage(k2)   [100000 samples each, seed 2026, p = C = 0.95]')
for n in (5, 12):
    x = np.random.default_rng(2026).standard_normal((100_000, n)); m, s = x.mean(1), x.std(1, ddof=1)
    k1, k2 = k_one_sided(n, .95, .95), k_two_sided(n, .95, .95)
    c1 = np.mean(stats.norm.cdf(m + k1*s) >= .95)
    c2 = np.mean(stats.norm.cdf(m + k2*s) - stats.norm.cdf(m - k2*s) >= .95)
    print(f'{n:2d} {k1:7.4f} {k2:7.4f} {c1:12.4f} {c2:12.4f}')
print()
print(' n     p     C   exact k2   Howe k2   rel diff')
for n in (10, 20, 50, 200):
    for p, c in ((0.95, 0.95), (0.99, 0.95), (0.90, 0.99)):
        h = stats.norm.ppf((1+p)/2) * math.sqrt((n-1)*(1+1/n)/stats.chi2.ppf(1-c, n-1))
        e = k_two_sided(n, p, c)
        print(f'{n:3d} {p:5.2f} {c:5.2f} {e:10.4f} {h:9.4f} {100*(e/h-1):+9.3f}%')
"
```

```text
 n      k1      k2   coverage(k1) coverage(k2)   [100000 samples each, seed 2026, p = C = 0.95]
 5  4.2027  5.0769       0.9502       0.9508
12  2.7363  3.1747       0.9507       0.9498

 n     p     C   exact k2   Howe k2   rel diff
 10  0.95  0.95     3.3934    3.3819    +0.341%
 10  0.99  0.95     4.4369    4.4446    -0.173%
 10  0.90  0.99     3.6166    3.5817    +0.975%
 20  0.95  0.95     2.7603    2.7523    +0.293%
 20  0.99  0.95     3.6210    3.6171    +0.107%
 20  0.90  0.99     2.6752    2.6592    +0.599%
 50  0.95  0.95     2.3816    2.3788    +0.117%
 50  0.99  0.95     3.1288    3.1262    +0.081%
 50  0.90  0.99     2.1660    2.1616    +0.204%
200  0.95  0.95     2.1429    2.1425    +0.019%
200  0.99  0.95     2.8162    2.8158    +0.016%
200  0.90  0.99     1.8656    1.8651    +0.029%
```

Monte Carlo coverage is within 0.002 of 0.95 in every case (standard error 0.0007). Howe's
approximation is within 1 % of the exact factor in these cases and closer as n grows
(interpretation of the run above).

## Whole suite

```bash
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest -q --cov=procval --cov-fail-under=95
```

```text
All checks passed!
27 files already formatted
Success: no issues found in 22 source files
TOTAL                               1668     62    96%
Required test coverage of 95% reached. Total coverage: 96.28%
227 passed in 33.79s
```

(The per-file coverage table is cut to its total line.)
