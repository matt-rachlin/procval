---
generated_by: Claude Opus 5.5 (claude-opus-5-5)
---
# Accuracy checks: capability and control

Each check below names its command; the output shown is a real run on 2026-12-01 (Python
3.13.14, the versions pinned in `uv.lock`). The sampling, MSA and validation modules are not
built yet and are not covered here. Not regulatory advice.

## What each test compares against

| Area | Test file | Expected values come from |
|---|---|---|
| Chart constants | `tests/test_constants.py` | Fetchable tables: University of York control-chart factors ([PDF](https://www.york.ac.uk/depts/maths/histstat/tables/controlfactors.pdf)), NIST/SEMATECH e-Handbook 6.3.2.1 ([page](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc321.htm)) and Wikipedia's c4 table, n = 2..10; closed forms for n = 2 and 3; seeded Monte Carlo |
| Chart limits | `tests/test_charts.py` | Closed forms derived in each test from the chart formulas; seeded false-alarm Monte Carlo against 2(1 - Phi(3)) |
| Run rules | `tests/test_rules.py` | Hand-built sequences from the rule definitions (Western Electric 1956; Nelson 1984); seeded Monte Carlo rates against closed forms |
| Capability | `tests/test_capability.py` | Closed forms (including a range-based Cp with subgroups of two, where Rbar / d2 = sqrt(pi) exactly); chi-square(2) closed-form quantiles; seeded interval-coverage Monte Carlo; hypothesis properties (Cpk <= Cp, Ppk <= Pp, Cpm <= Pp) |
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

```bash
uv run python -c "
import sys; sys.path.insert(0, 'tests')
from test_capability import _coverage
cp, cpk, cpm = _coverage(60, 4000, 2024)
print(f'coverage of nominal 95% intervals, n=60, 4000 samples, seed 2024: Cp {cp:.4f}  Cpk {cpk:.4f}  Cpm {cpm:.4f}')
"
```

```text
coverage of nominal 95% intervals, n=60, 4000 samples, seed 2024: Cp 0.9470  Cpk 0.9510  Cpm 0.9447
```

The binomial standard error at 4000 samples is 0.0034, so all three are within two standard
errors of 0.95 (interpretation of the run above).

## Whole suite

```bash
uv run ruff check && uv run mypy && uv run pytest
```
