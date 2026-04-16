# Progressive ML System (V1 to V5)

Predict student final grade (`G3`) from tabular student profile data and compare progressively improved ML pipelines from `v1` through `v5`.

## What this project contains

```text
project/
├── app.py                  # Flask API + frontend host
├── train.py                # Simple training entrypoint
├── train_models.py         # Trains all model versions and saves artifacts
├── models/
│   ├── v1_baseline.py
│   ├── v2_improved.py
│   ├── v3_feature_engineering.py
│   ├── v4_advanced_model.py
│   └── v5_optimized.py
├── utils/
│   └── preprocess.py
├── docs/                   # Frontend pages
├── data/
│   └── dataset.csv
├── artifacts/              # Trained model files and report output
├── requirements.txt
└── README.md
```

## Why `.venv` is not included

`.venv` is a machine-local virtual environment folder. It is not created automatically until you run the setup commands, and it should not be committed to source control.

## Quick setup (portable workflow)

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

Train all models and generate artifacts:

```bash
python train.py
```

Run the web app:

```bash
python app.py
```

Then open:

- `http://127.0.0.1:5000/`
- `http://127.0.0.1:5000/dataset.html`

## API endpoints

- `POST /api/predict` - predict `G3` from input features
- `POST /api/train` - retrain all model versions
- `GET /api/model-code/<version>` - return model source
- `GET /api/dataset` - return chart-ready dataset payload

## Notes for portability

- Keep dataset path relative (`data/dataset.csv`) as done in the code.
- Rebuild models on each machine (`python train.py`) instead of copying `artifacts`.
- Use `requirements.txt` for reproducible dependency install.
