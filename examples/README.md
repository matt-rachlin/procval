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
| `gauge_study.csv` | crossed gauge study, 10 parts x 3 operators x 3 trials, random-effects model; tolerance 0.4 mm | sd part 0.08, operator 0.012, interaction 0.006, repeatability 0.01 mm; %SV(GRR) 20.47 |
| `seal_strength.csv` | seal strength, 30 pouches per run: OQ means 15, 19, 23 (sd 1.2), PQ three runs mean 19 (sd 1.3); spec 10 to 30 N/15 mm | means and sds in `truth.json` |

`sealing_validation.yaml` is a hand-written IQ/OQ/PQ description of a fictional heat sealer
that reads `seal_strength.csv`; it is the input to `procval report`.

Try:

```bash
uv run procval capability examples/capability_normal.csv -c diameter --lsl 9.7 --usl 10.4 --subgroup-size 5
uv run procval chart examples/xbar_shift.csv -t xbar-r -c value --subgroup-column subgroup --baseline 20 --rules both
uv run procval chart examples/individuals_drift.csv -t imr -c torque --baseline 25 --rules nelson
uv run procval chart examples/p_lots.csv -t p -c defectives --size-column inspected
uv run procval grr examples/gauge_study.csv -c thickness --tolerance 0.4 --method both
uv run procval plan attribute --aql 0.01 --rql 0.05
uv run procval report examples/sealing_validation.yaml -o report.md
```
