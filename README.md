# Online Purchase Intent Predictor

A Streamlit application that estimates whether an e-commerce browsing session will result in a purchase. It uses trained scikit-learn-compatible models and presents both an interactive single-session scorer and CSV batch prediction workflow.

## Features

- Interactive purchase-probability prediction
- Adjustable decision threshold
- High- and low-intent presets
- Input explanations for behavioral features
- Batch CSV prediction with downloadable results
- Runtime version display to help diagnose model compatibility

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The public repository includes the selected inference model and sample dataset. Larger experimental model variants, notebooks, archives, and assignment documents are excluded to keep the repository focused and reproducible.

## Data

The app uses the Online Shoppers Intention feature schema. Do not upload personal or confidential customer data.

## Author

Redwan Ibney Hasan
