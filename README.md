# Federated Learning for Recommendation Systems

Research workbench for federated multi-modal product recommendation with Amazon Reviews data, training, evaluation and interactive demos.

Experimental research repository. Shares many files with DATN; retain both until the canonical version and history are reviewed.

## Key features

- Federated multi-modal recommendation models and experiments.
- Amazon review data preparation and configured training pipeline.
- API, dashboard and interactive demo components.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) | Current end-to-end project guide |
| [`HUONG_DAN_CHAY_VSCODE.md`](HUONG_DAN_CHAY_VSCODE.md) | IDE-oriented setup |
| [`src/`](src/) | Data, models, federated training, API and evaluation |
| [`configs/`](configs/) | Experiment configuration |
| [`demo/`](demo/) | Demo frontend |
| [`notebooks/`](notebooks/) | Research notebooks |

## Getting started

From the repository root, use an isolated development environment and the commands appropriate for your platform.

```bash
python -m venv .venv
# Activate .venv (Windows: .\.venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python run_pipeline.py --help
python run_quick_test.py
```

Follow PROJECT_GUIDE.md for dataset setup, training commands and evaluation. Older README references to missing documents have been replaced with verified paths. The absence of a measured result here is intentional: rerun experiments before citing performance.

## Validation and maintenance

The README describes the existing files and documentation. Runtime behavior, dependencies and deployment readiness need to be verified in the target environment before relying on this project.
