
# Disease Prediction Toolkit — Heart Disease (UCI)

This submission contains a complete end-to-end ML pipeline for **Heart Disease** prediction using the UCI-style dataset (Cleveland).

Included files:
- `heart_disease_toolkit.ipynb` — Colab-ready notebook (full pipeline + Gradio demo)
- `run_models.py` — Script to run training + tuning locally
- `presentation.pptx` — 5-slide project presentation
- `requirements.txt` — Python dependencies

## How to run (Colab)
1. Upload `heart_disease_toolkit.ipynb` to Google Colab.
2. Run all cells; the notebook auto-downloads a public `heart.csv` by default but you can upload your own file.
3. Final cell saves `best_heart_model.joblib` and creates a Gradio demo (run `demo.launch(share=True)` in Colab to test).

## How to run (local)
```bash
pip install -r requirements.txt
python run_models.py --data heart.csv --target target
```

## Notes
- Target is normalized to binary (0 = no disease, 1 = disease).
- Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion matrices, ROC curves.
- The notebook includes SHAP explainability (optional; may require additional install).
