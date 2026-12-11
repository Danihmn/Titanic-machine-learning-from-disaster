# 🚢 Titanic: Machine Learning from Disaster

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

My solution for the classic Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic).

The goal: use passenger data (age, sex, ticket class, family, etc.) to **predict who survived** the Titanic.

> 📚 This is a **study project**. I built it to practice the full Machine Learning flow: data analysis, feature engineering, pipelines and model evaluation. Everything is in one Jupyter Notebook, with no Python scripts.

---

## 🔎 What I did

1. **Exploratory Data Analysis (EDA)**: histograms, correlations with `Survived`, and survival rates by sex, family and ticket group.
2. **Feature engineering**: I created new columns from the raw data:
   - `GroupSize`: how many people share the same ticket.
   - `FarePerPerson`: `Fare / GroupSize`.
   - `Title`: taken from the name (Mr, Mrs, Miss, Master...). Rare titles are grouped into `Officer` and `Noble`.
3. **Custom transformer**: `AgeTransformer` fills the missing `Age` values using the mean age of each `Title`.
4. **Scikit-learn pipeline**: `Pipeline` + `ColumnTransformer` + `FunctionTransformer` + `OneHotEncoder`, so all the preprocessing runs inside cross-validation (no data leakage).
5. **Model and evaluation**: `LogisticRegression` with 20-fold cross-validation, confusion matrix and ROC curve.

## 💡 Key insights

- **Sex is the strongest signal**: 74% of women survived, against only 19% of men.
- **Social class matters**: `Pclass` (-0.34) and `Fare` (+0.26) have the highest correlation with survival among numeric columns.
- **Title carries a lot of information**: `Mr` survived 16% of the time, `Mrs` 79% and `Miss` 70%.
- **Family size is not simple**: being with family helped women more than men.

## 📈 Results

| Metric                              | Score  |
| ----------------------------------- | ------ |
| Accuracy (mean of 20-fold CV)       | 82.94% |
| ROC AUC (cross-validated)           | 0.867  |

Model: `LogisticRegression(max_iter=1000)`. Not bad for a simple baseline.

## 🛠️ Tech stack

- Python 3.14
- pandas and NumPy
- Matplotlib
- scikit-learn
- JupyterLab
- [uv](https://docs.astral.sh/uv/) for dependency management

## 📁 Project structure

```
.
├── titanic.ipynb       # Full analysis, pipeline and model
├── datasets/           # Kaggle CSV files (train, test, gender_submission)
├── pyproject.toml      # Project dependencies
├── uv.lock             # Locked versions
└── README.md
```

## ▶️ How to run

1. Clone the repository:

   ```bash
   git clone https://github.com/Danihmn/Titanic-machine-learning-from-disaster.git
   cd Titanic-machine-learning-from-disaster
   ```

2. The Kaggle data is already in the `datasets/` folder (`train.csv`, `test.csv`, `gender_submission.csv`). You can also get it from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic/data).

3. Install the dependencies:

   ```bash
   uv sync
   ```

4. Open JupyterLab and run `titanic.ipynb`:

   ```bash
   uv run jupyter lab
   ```

## 🚀 Next steps

- Find more good features (the next idea in the notebook, before changing the model).
- Try other models: Random Forest, Gradient Boosting, SVM.
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Predict on `test.csv` and submit to Kaggle.
