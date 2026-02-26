# Contributing to DiagBoostTS

Thank you for considering contributing to DiagBoostTS. This document provides guidelines for contributing to the project.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/danielregalado/diagboost-ts.git
cd diagboost-ts

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install in development mode with all extras
pip install -e ".[full,dev]"
```

## Project Structure

```
diagboost-ts/
├── diagboost_ts/          # Source code
│   ├── core/              # Main engine and configuration
│   ├── preprocessing/     # Profiling, transformations, differencing
│   ├── features/          # Fourier terms, lag selection
│   ├── models/            # SARIMAX, Prophet, BSTS wrappers
│   ├── diagnostics/       # Statistical tests and corrections
│   ├── cv/                # Cross-validation windows and metrics
│   ├── ensemble/          # Model weighting and selection
│   ├── uncertainty/       # Conformal prediction intervals
│   ├── reporting/         # Visualizations and architecture reports
│   └── utils/             # Math utilities and validators
├── docs/                  # Theory and architecture documentation
├── examples/              # Jupyter notebook examples
└── tests/                 # Test suite
```

## How to Contribute

### Reporting Bugs

Open an issue on GitHub with:
- A minimal reproducible example
- Expected vs actual behavior
- Python version and OS
- Output of `pip list | grep -E "diagboost|numpy|pandas|statsmodels"`

### Suggesting Features

Open an issue with the `enhancement` label describing:
- The problem your feature would solve
- Your proposed approach
- Any relevant references or papers

### Submitting Code

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Add tests if applicable
5. Ensure existing tests pass: `pytest tests/`
6. Commit with a descriptive message
7. Push to your fork and open a Pull Request

### Code Style

- Follow PEP 8 conventions
- Use type hints for function signatures
- Write docstrings in NumPy/SciPy style
- Keep functions focused and under 50 lines where possible

### Adding a New Model Wrapper

1. Create a new file in `diagboost_ts/models/`
2. Subclass `BaseModelWrapper` from `base.py`
3. Implement `fit()`, `predict()`, and `get_fitted_values()`
4. Register the model name in `engine.py` `_create_model()`
5. Add to `DiagBoostConfig.models` options

### Adding a New Diagnostic Test

1. Add the test function to `diagnostics/battery.py`
2. Map the failure to a corrective action in `diagnostics/decision_matrix.py`
3. Implement the correction in `diagnostics/corrections.py`
4. Update the priority list in `battery.py` `_determine_priority_action()`

## Questions?

Open an issue or reach out to Daniel Regalado at dxr1491@miami.edu.
