import io
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.neighbors import LocalOutlierFactor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report
)
from sklearn.utils.multiclass import type_of_target


def audit_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    profile = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(dropna=True),
        "duplicate_column_values": [False] * df.shape[1],
    })
    profile.index.name = "column"
    return profile.reset_index()


def clean_dataframe(df, numeric_strategy="median", categorical_strategy="most_frequent",
                    categorical_constant="Unknown", drop_duplicates=True):
    out = df.copy()
    before_rows = len(out)
    duplicate_count = int(out.duplicated().sum())
    if drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)

    numeric_cols = out.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = out.select_dtypes(exclude=np.number).columns.tolist()

    if numeric_cols:
        if numeric_strategy in ("mean", "median", "most_frequent"):
            imp = SimpleImputer(strategy=numeric_strategy)
        elif numeric_strategy == "knn":
            imp = KNNImputer(n_neighbors=min(5, max(1, len(out)-1)))
        elif numeric_strategy == "iterative":
            imp = IterativeImputer(random_state=42, max_iter=10)
        else:
            raise ValueError("Unsupported numeric imputation strategy.")
        out[numeric_cols] = imp.fit_transform(out[numeric_cols])

    if categorical_cols:
        if categorical_strategy == "constant":
            imp = SimpleImputer(strategy="constant", fill_value=categorical_constant)
        else:
            imp = SimpleImputer(strategy="most_frequent")
        out[categorical_cols] = imp.fit_transform(out[categorical_cols])

    log = {
        "rows_before": before_rows,
        "rows_after": len(out),
        "duplicate_rows_found": duplicate_count,
        "duplicate_rows_removed": duplicate_count if drop_duplicates else 0,
        "missing_cells_before": int(df.isna().sum().sum()),
        "missing_cells_after": int(out.isna().sum().sum()),
        "numeric_strategy": numeric_strategy,
        "categorical_strategy": categorical_strategy,
    }
    return out, log


def detect_anomalies(df, features, algorithm="Isolation Forest", contamination=0.05):
    if not features:
        raise ValueError("Select at least one numeric feature.")
    data = df[features].copy()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.fillna(data.median(numeric_only=True))
    if data.isna().any().any():
        data = data.fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(data)
    if algorithm == "Isolation Forest":
        model = IsolationForest(contamination=contamination, random_state=42)
        labels = model.fit_predict(X)
        scores = model.decision_function(X)
    else:
        model = LocalOutlierFactor(contamination=contamination, n_neighbors=min(20, max(2, len(X)-1)))
        labels = model.fit_predict(X)
        scores = model.negative_outlier_factor_
    result = df.copy()
    result["anomaly_score"] = scores
    result["is_anomaly"] = labels == -1
    return result


def _build_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def train_and_evaluate(df, target, task="Auto-detect", test_size=0.2):
    data = df.dropna(subset=[target]).copy()
    if len(data) < 10:
        raise ValueError("At least 10 non-missing target rows are recommended.")
    y = data[target]
    X = data.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("The dataset needs at least one feature besides the target.")
    inferred = type_of_target(y)
    if task == "Auto-detect":
        task = "Classification" if inferred in ("binary", "multiclass") else "Regression"
    if task == "Classification":
        if y.nunique() < 2:
            raise ValueError("Classification target must contain at least two classes.")
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
            "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        }
        rows, fitted = [], {}
        for name, estimator in models.items():
            pipe = Pipeline([("prep", _build_preprocessor(X)), ("model", estimator)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            rows.append({
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision_weighted": precision_score(y_test, pred, average="weighted", zero_division=0),
                "recall_weighted": recall_score(y_test, pred, average="weighted", zero_division=0),
                "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0)
            })
            fitted[name] = (pipe, pred)
        comparison = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)
        best = comparison.iloc[0]["model"]
        pipe, pred = fitted[best]
        return {
            "task": task, "best_model": best,
            "metrics": {k: float(v) for k,v in comparison.iloc[0].drop("model").to_dict().items()},
            "comparison": comparison,
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        }
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        models = {
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
            "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42)
        }
        rows = []
        for name, estimator in models.items():
            pipe = Pipeline([("prep", _build_preprocessor(X)), ("model", estimator)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            rows.append({
                "model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                "R2": r2_score(y_test, pred)
            })
        comparison = pd.DataFrame(rows).sort_values("RMSE")
        best = comparison.iloc[0]["model"]
        return {
            "task": task, "best_model": best,
            "metrics": {k: float(v) for k,v in comparison.iloc[0].drop("model").to_dict().items()},
            "comparison": comparison,
            "confusion_matrix": None
        }


def make_download(df):
    return df.to_csv(index=False).encode("utf-8")
