# CNN Training & Inference UI

This project provides a Streamlit UI for training and inference on:
- MNIST
- Cats vs Dogs (from `./data`)

It includes training curves, layer-wise weight distributions, inference visualizations, and explainability via Captum.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Cats vs Dogs dataset must be located at:
```
./data/train/cats
./data/train/dogs
./data/test/cats
./data/test/dogs
```

The app will create a 70/20/10 train/val/test split internally.

MNIST is downloaded automatically to `./mnist_data`.

## Run

```bash
streamlit run frontend/app.py
```
