# soft-metrics

TODO documentation


## Replicating the paper

```bash
pip install -e .
python3 scripts/03-points_figure.py
python3 scripts/04-points_toml.py
```

### Toy examples

```bash
pip install -e ".[dev]"
python3 scripts/12a-toy_example_distribution.py
python3 scripts/12b-toy_example_tiny_mt.py --loss ce --out-dir computed/toy_outputs/12b/ce
python3 scripts/12c-toy_example_attribution.py
python3 scripts/12-tables.py
```

For the training parameters and data details of each run, see `python3 scripts/12b-toy_example_tiny_mt.py --help` and the appendix of the paper.


## Contributing

Before adding code, make sure to run the following locally and resolve any warnings
```bash
pyright       # check code with type checker
ruff check    # check code for antipatterns
ruff format   # format code
```