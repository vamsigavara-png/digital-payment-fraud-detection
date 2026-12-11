"""Model zoo, preprocessing pipeline and the calibrated model that gets saved with Joblib."""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .feature_engineering import TypeAmountDeviation, add_features

ISO_NAME = "Isolation Forest (anomaly)"


def numeric_columns(df):
    return [c for c in df.columns if c != "type"]


def build_preprocessor():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["type"]),
         ("num", StandardScaler(), numeric_columns)],
        verbose_feature_names_out=False)


def make_pipeline(estimator, smote=False):
    """prepared transactions -> engineered features -> amount deviation -> encode/scale -> [SMOTE] -> model"""
    steps = [("features", FunctionTransformer(add_features)),
             ("deviation", TypeAmountDeviation()),
             ("prep", build_preprocessor())]
    if smote:
        steps.append(("smote", SMOTE(sampling_strategy=0.2, random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


class IsolationScorer(BaseEstimator, ClassifierMixin):
    """Isolation Forest behind a predict_proba interface. Unsupervised in spirit: it is fitted
    on legitimate-looking (label 0) transactions only and scores how isolated a new one is."""

    def __init__(self, n_estimators=200, random_state=RANDOM_STATE):
        self.n_estimators, self.random_state = n_estimators, random_state

    def fit(self, X, y=None):
        X = np.asarray(X)
        if y is not None:
            X = X[np.asarray(y) == 0]
        self.model_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state,
                                      n_jobs=-1).fit(X)
        s = -self.model_.score_samples(X)
        self.lo_, self.hi_ = np.percentile(s, 1), np.percentile(s, 99.9)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = -self.model_.score_samples(np.asarray(X))
        z = np.clip((s - self.lo_) / max(self.hi_ - self.lo_, 1e-9), 0, 1)
        return np.column_stack([1 - z, z])


def build_candidates(pos_weight):
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
        "XGBoost": make_pipeline(XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight, eval_metric="aucpr", tree_method="hist", n_jobs=-1,
            random_state=RANDOM_STATE)),
        "XGBoost + SMOTE": make_pipeline(XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE), smote=True),
        "LightGBM": make_pipeline(LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=100,
            reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            scale_pos_weight=min(pos_weight, 20.0), verbose=-1, n_jobs=-1,
            random_state=RANDOM_STATE)),
        ISO_NAME: make_pipeline(IsolationScorer()),
    }


class CalibratedModel:
    """Fitted pipeline + isotonic calibrator. Training uses down-sampled legitimate transactions and
    class weights, so raw scores overstate fraud risk; the calibrator (fitted on the full-distribution
    validation period) maps them back to realistic probabilities."""

    def __init__(self, pipeline, calibrator, name):
        self.pipeline, self.calibrator, self.name = pipeline, calibrator, name

    def raw_score(self, X):
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba_pos(self, X):
        return np.clip(self.calibrator.predict(self.raw_score(X)), 0.0, 1.0)


def assign_tier(p, cutoffs):
    p = np.asarray(p)
    return np.where(p >= cutoffs["high_min"], "High",
                    np.where(p >= cutoffs["medium_min"], "Medium", "Low"))
