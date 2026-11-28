# NLP Project – Group 2: Banking Customer Intent Classification (ARTI 501)

Classifies a short banking customer-service message into one of 77 intents (BANKING77) and compares
**TF-IDF + Logistic Regression** with **pretrained sentence embeddings (all-MiniLM-L6-v2) + Logistic Regression**.

## Team
| Member | ID | Responsibility |
|---|---|---|
| Zainab Saeed Almaghaslah | 2230006830 | All code: data preparation, both methods, evaluation, error-case selection, Try it cell |
| Amal Saad Alghamdi | 2230003828 | Report, appendix, original examples |
| Ibtisam Ahmad Alsuhaymi | 2230006103 | Report, slides, error explanations, original examples |

## Run it (VS Code)
1. Install VS Code extensions **Python** and **Jupyter**.
2. `git clone https://github.com/ZSALMAGHASLAH/NLP_Project_Group2.git` and open the folder in VS Code.
3. Create an environment: `python -m venv .venv`, then activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS).
4. Open `NLP_Project_Group2.ipynb`, select the `.venv` kernel, then **Restart** → **Run All**.

Data downloads automatically into `data/`. Models are saved to `models/` and results to `results/`.
The *Try it* cell loads the saved model and does not retrain.

## Interface between files
- `load_splits()` returns `train_df, dev_df, test_df`, each with columns `text` and `label`.
- `train_tfidf()` / `train_embedding()` return a fitted model with `.predict(list_of_texts)` and `.predict_proba(...)`, and save it to `models/`.
- `evaluate.save_results()` writes `results/test_predictions.csv`, which is the input for error analysis.
