# Student outcome explorer

Streamlit application for Team 19's student-outcome project. It uses the fitted Week 3 XGBoost Pipeline to predict Dropout, Enrolled and Graduate from first-semester data, with a SHAP explanation for the Dropout score.

Live application: [projectmlteam19.streamlit.app](https://projectmlteam19.streamlit.app/).

## Run locally

Use Python 3.13. From the repository root:

```bash
python -m pip install -r Week4/Alibek/requirements.txt
streamlit run Week4/Alibek/app.py
```

Open `http://localhost:8501`. The app loads the exported model; it does not train or search hyperparameters on startup.

## Use the application

**Single student:** choose a historical example or a custom profile, edit the first-semester and background fields, and select **Predict outcome**. The result contains three class probabilities and a Dropout SHAP waterfall. The waterfall shows input values in their original units; its effects use the model's raw score scale.

**Batch CSV:** download the sample, preserve its feature column names, and upload a comma-, semicolon- or tab-separated UTF-8 file. Up to 1,000 rows and 5 MB are accepted. Blank feature cells use the fitted imputers. A full original-dataset CSV is also accepted; target and excluded columns do not enter prediction. Download the results and choose a row for its explanation.

The examples are held-out UCI records. Recorded outcomes are shown only for an unmodified example. Results describe a research prototype; they do not establish future-cohort performance or causal effects.

## Deploy to Streamlit Community Cloud

The repository is `ML-project-2026-Drop-Out/ML-final-project`. `alibekbtu` has repository admin permissions and can deploy it from a connected Community Cloud account. Streamlit must also have access to the GitHub organization; an organization owner may need to grant that access. After deployment, pushes to the linked branch update the application automatically.

1. Sign in to Community Cloud and connect GitHub account `alibekbtu`. The repository is private: in workspace **Settings → Linked accounts**, enable private-repository access and authorize the organization if requested.
2. Open [the prefilled deployment page](https://share.streamlit.io/deploy?repository=ML-project-2026-Drop-Out%2FML-final-project&branch=main&mainModule=Week4%2FAlibek%2Fapp.py).
3. Confirm repository `ML-project-2026-Drop-Out/ML-final-project`, branch `main`, and entrypoint `Week4/Alibek/app.py`.
4. In **Advanced settings**, select **Python 3.13**, then select **Deploy**.
5. In the deployed app's **Settings → Sharing → Who can view this app**, select **This app is public and searchable**. Apps deployed from private repositories start private; this setting makes the app accessible without changing the repository's visibility.
6. Verify the resulting URL without signing in. Test a single student, a CSV prediction and SHAP from another device and network.

`requirements.txt` beside the entrypoint provides the dependencies, including the CPU-only XGBoost package on Linux. The application reads its artifacts relative to its own file, so it also runs when Community Cloud uses the repository root as its working directory. No API keys are required.

The linked deployment uses `main` and entrypoint `Week4/Alibek/app.py`. New commits update this application automatically.

## Model and reproducibility

`modeling.py` reproduces the Week 2/3 feature construction, preprocessing and frozen L1 selector. `train_model.py` reads the selected hyperparameters from the executed Week 3 notebook, fits the original stratified training split and exports the Pipeline, metadata and examples:

```bash
python Week4/Alibek/train_model.py
python -m unittest discover -s Week4/Alibek/tests -p 'test_*.py' -v
```

The exported artifact reproduces CV Dropout AP **0.833931 ± 0.019595** and held-out Dropout AP **0.828182**. The test MCC is **0.532818**. The model was selected by training CV, independently of the test results. Dataset, notebook and artifact hashes, package versions and split details are recorded in `artifacts/metadata.json`.

## Offline demo backup

Open `demo_backup.html` directly in a browser when the live application is unavailable. The file includes four fixed example profiles, their actual predictions and SHAP plots, with no external resources. It switches between recorded results and does not calculate predictions for new inputs.

Regenerate it after changing the model:

```bash
python Week4/Alibek/create_demo_backup.py
```

## Optional Docker deployment

```bash
docker build -t team19-student-outcomes Week4/Alibek
docker run --rm -p 8501:8501 team19-student-outcomes
```

The container supports a hosting provider's `PORT` variable and includes an HTTP healthcheck. Streamlit Community Cloud uses the Python entrypoint directly and does not need this Dockerfile.

## Sources

- [UCI dataset and variable descriptions](https://archive.ics.uci.edu/api/dataset?id=697), [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). The categorical labels in `data/feature_dictionary.json` come from this metadata.
- [Community Cloud GitHub access requirements](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account).
- [Community Cloud dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).
- [Community Cloud app sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).
