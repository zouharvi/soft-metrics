# soft-metrics

TODO documentation


## Replicating the paper

```bash
pip install -e .
python3 scripts/03-points_figure.py
python3 scripts/04-points_toml.py
```


## Contributing

Before adding code, make sure to run the following locally and resolve any warnings
```bash
pyright       # check code with type checker
ruff check    # check code for antipatterns
ruff format   # format code
```