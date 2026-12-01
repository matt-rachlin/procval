---
generated_by: Claude Opus 5.5 (claude-opus-5-5)
---
# Examples

Synthetic, fictional data with known truth. Nothing here comes from a real company, device or
patient. Regenerate with:

```bash
uv run python examples/generate.py
```

The generator uses `numpy.random.default_rng(20261201)`, and
`tests/test_cli_and_examples.py::test_examples_are_reproducible` checks that the committed files
are byte-for-byte what it writes. The generating parameters are in `truth.json`.

| File | Model | Truth |
|---|---|---|
| `capability_normal.csv` | 25 subgroups of 5, N(10.0, 0.1), specs 9.7 to 10.4 | Cp 1.1667, Cpk 1.0 |
| `xbar_shift.csv` | 30 subgroups of 5, N(50, 2); mean 53 from subgroup 21 | shift at index 20 |
| `individuals_drift.csv` | 40 points, N(100, 1); +0.4 per point from point 26 | drift at index 25 |
| `p_lots.csv` | 30 lots of 180 to 220, binomial p = 0.03; lot 25 p = 0.12 | special cause at index 24 |

Try:

```bash
uv run procval capability examples/capability_normal.csv -c diameter --lsl 9.7 --usl 10.4 --subgroup-size 5
uv run procval chart examples/xbar_shift.csv -t xbar-r -c value --subgroup-column subgroup --baseline 20 --rules both
uv run procval chart examples/individuals_drift.csv -t imr -c torque --baseline 25 --rules nelson
uv run procval chart examples/p_lots.csv -t p -c defectives --size-column inspected
```
