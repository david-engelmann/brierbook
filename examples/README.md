# brierbook examples

Each Python example runs against the bindings built as in the README's [Python build](../README.md#from-python). Run one with `python examples/<name>.py`.

| Example | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | Two cloned judges discounted against one calibrated judge on a binary market, then a `score_bts` poll with no ground truth |
| [categorical_and_calibration.py](./categorical_and_calibration.py) | Two cloned judges discounted on a three-class `CategoricalMarket`, and `calibration_report` for two judges |

The Rust example is [crates/brierbook/examples/quickstart.rs](../crates/brierbook/examples/quickstart.rs). Run it with `cargo run -q -p brierbook --example quickstart`.

[docs/how-it-works.md](../docs/how-it-works.md) works the quickstart by hand.
