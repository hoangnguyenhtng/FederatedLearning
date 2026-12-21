# Federated Recommender — Research Workbench

Research workbench for federated multi-modal product recommendation with Amazon Reviews data, training, evaluation and interactive demos.

**Repository:** `federated-recommender-research`  
**Technology:** Python, federated model training, Amazon Reviews data, configs, experiments and demo  
**Visibility:** Public  

Experimental research repository. Shares many files with federated-multimodal-recommender-thesis; retain both until the canonical version and history are reviewed.

## Key features

- Federated multi-modal recommendation models and experiments.
- Amazon review data preparation and configured training pipeline.
- API, dashboard and interactive demo components.

## Project workflow

Prepare data → configure federated experiments → train/aggregate → evaluate → inspect demo.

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

Use the GitHub **Code** menu to copy the current clone URL, clone the repository, and open its root folder. Follow the environment and project-specific instructions below.

From the repository root, use an isolated development environment and the commands appropriate for your platform.

```bash
python -m venv .venv
# Activate .venv (Windows: .\.venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python run_pipeline.py --help
python run_quick_test.py
```

Follow PROJECT_GUIDE.md for dataset setup, training commands and evaluation. The absence of a measured result here is intentional: rerun experiments before citing performance.

## Verification checklist

Reproduce quick test and one documented experiment, report settings and measured metrics. Compare the related thesis repository before deciding which version is canonical.

These are recommended verification steps, not a claim that this README update executed builds, tests or device integration. Record the environment, inputs and observed results before relying on the project.

## License and attribution

No root-level license file was found during this review. Do not assume permission to redistribute; retain original credits and check licenses in nested projects, external libraries and assets.
