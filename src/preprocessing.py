import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM_COLS = ["age", "tenure", "monthly_charges"]
CAT_COLS = ["gender"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "churn"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage simple : NaN numériques -> médiane, NaN texte -> 'Other'."""
    df = df.copy()
    for col in df.columns:
        if col == TARGET:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Other")
    return df


def build_model(n_estimators: int = 200, max_depth: int = 8, random_state: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    return Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
