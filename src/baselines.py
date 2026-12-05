"""Simple, interpretable baseline to compare against boosted trees."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss


def make_logistic_baseline():
    return Pipeline([
        ("imputer",SimpleImputer(strategy="median",add_indicator=True)),
        ("scale",StandardScaler()),
        ("model",LogisticRegression(C=.15,class_weight="balanced",max_iter=2000,
                                   solver="lbfgs",random_state=42))
    ])


def evaluate_probabilities(y_true,prob):
    p=np.clip(np.asarray(prob),1e-6,1-1e-6)
    y=np.asarray(y_true)
    return {"roc_auc":roc_auc_score(y,p) if np.unique(y).size>1 else np.nan,
            "balanced_accuracy":balanced_accuracy_score(y,p>=.5),
            "brier":brier_score_loss(y,p)}
