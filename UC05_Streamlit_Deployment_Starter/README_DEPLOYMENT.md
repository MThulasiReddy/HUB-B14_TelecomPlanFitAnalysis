# UC05 Streamlit deployment

## What the app does
- Accepts one customer's snapshot-time features.
- Predicts next-30-day churn probability using the selected Logistic Regression model.
- Predicts next-month data usage using HistGradientBoostingRegressor.
- Assigns a descriptive KMeans segment.
- Uses the exact fitted preprocessors exported from the notebook.

## 1. Export artifacts from your executed notebook

Run this cell after the notebook has trained and selected the models. The notebook already saves these objects in its `outputs` directory. Copy the following files into this deployment folder:

- `churn_model.pkl` (selected Logistic Regression model)
- `churn_preprocessor.pkl`
- `usage_regression_model.pkl`
- `regression_preprocessor.pkl`
- `kmeans_model.pkl`
- `kmeans_scaler.pkl`

Important: The notebook's selected model is Logistic Regression based on validation PR-AUC. If you rerun training and a different model wins, update the export and app prediction code accordingly. This app expects a scikit-learn classifier with `predict_proba`.

## 2. Local folder layout

```text
UC05_Streamlit_Deployment/
├── app.py
├── requirements.txt
├── README_DEPLOYMENT.md
├── churn_model.pkl
├── churn_preprocessor.pkl
├── usage_regression_model.pkl
├── regression_preprocessor.pkl
├── kmeans_model.pkl
└── kmeans_scaler.pkl
```

Do not upload the 293 MB raw JSONL dataset to Streamlit Community Cloud. The app only needs the fitted artifacts.

## 3. Test locally (Windows)

Open Command Prompt in this folder:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## 4. Deploy to Streamlit Community Cloud

1. Create a GitHub repository for the deployment folder.
2. Add `app.py`, `requirements.txt`, `README_DEPLOYMENT.md`, and the six model artifact files.
3. Do not add the raw dataset, notebook checkpoints, virtual environment, or temporary files.
4. Push the repository to GitHub.
5. Open https://share.streamlit.io/ and sign in with GitHub.
6. Select the repository, branch, and `app.py` as the main file.
7. Deploy and inspect the app logs if dependencies or model loading fail.

Model files are binary artifacts. If GitHub rejects their size, use Git LFS or a supported model-artifact hosting option. Keep the repository private if the dataset-derived artifacts should not be public, subject to your hosting plan's support.

## 5. Model and data cautions

- This is a classroom prototype using fictional/simulated data.
- Do not enter real customer personal or confidential information.
- The app's 50% display threshold is not the business's 8% capacity policy.
- To form a real 8% queue, score the complete eligible population, rank by probability, and select the top 8%.
- Predictions do not prove an offer will prevent churn.
- Model artifacts should be loaded only from a trusted source because joblib/pickle files can execute code when deserialized.
