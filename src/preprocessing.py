from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = ["age", "tenure", "monthly_charges"]
CAT_FEATURES = ["gender"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def build_model(n_estimators: int = 200, max_depth: int = 8, random_state: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    return Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
