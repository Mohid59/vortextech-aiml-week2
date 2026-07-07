# Titanic Survival Prediction — Binary Classification

Week 2 of the VortexTech AI/ML internship track. This project trains and evaluates a **binary classifier** that predicts whether a passenger survived the Titanic disaster, moving from data cleaning and EDA (Week 1) to predictive modeling. Two scikit-learn models — Logistic Regression and a Decision Tree — are trained on the cleaned dataset and compared across four evaluation metrics.

## Dataset

- **Source:** [Titanic dataset (Data Science Dojo mirror)](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv) — included in this repo at `data/titanic.csv` (891 rows).
- **Target variable:** `Survived` — binary label where `1` = passenger survived and `0` = passenger did not survive (~62/38 class split).

## Approach

1. **Cleaning** (carried over from Week 1): median-impute `Age`, drop `Cabin`, mode-impute `Embarked`, drop duplicates.
2. **Encoding:** one-hot encode `Sex` and `Embarked` with `pd.get_dummies(drop_first=True)` — avoids the false ordering a label encoder would impose.
3. **Split:** stratified 80/20 train/test split (`random_state=42`) preserving the survival ratio in both splits.
4. **Models:** Logistic Regression (in a `StandardScaler` pipeline — no data leakage) vs Decision Tree (`max_depth=4` to limit overfitting).
5. **Evaluation:** accuracy, precision, recall, F1-score, classification reports, confusion matrices, and feature importances.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.793 | 0.667 | 0.724 |
| Decision Tree (max_depth=4) | 0.788 | 0.844 | 0.551 | 0.667 |

Logistic Regression performed best on the held-out test set (accuracy 0.804 vs 0.788), comfortably beating the ~62% naive "nobody survives" baseline. Full interpretation and improvement ideas are in the notebook's summary section.

## How to Run

```bash
git clone https://github.com/<your-username>/vortextech-aiml-week2.git
cd vortextech-aiml-week2
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate
pip install -r requirements.txt
jupyter notebook titanic_classification.ipynb
```

## Repo Structure

```
vortextech-aiml-week2/
├── data/
│   └── titanic.csv              # Raw dataset (891 rows)
├── titanic_classification.ipynb # Main deliverable — fully executed notebook
├── requirements.txt             # Pinned dependencies
├── README.md
└── .gitignore
```

## Author

`<YOUR NAME>` — VortexTech AI/ML Internship, Week 2
