"""
Leakage-aware expanding walk-forward evaluation, feature ablations, calibration,
and final model serialization. Metrics are reported per fold and pooled OOF.
"""
import os, sys, json, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
 recall_score, f1_score, roc_auc_score, average_precision_score, log_loss, brier_score_loss)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE
from src.features import FEATURE_COLUMNS

SENTIMENT_FEATURES = [c for c in FEATURE_COLUMNS if c.startswith("sentiment_") or c in
                      ("news_count","has_news","positive_share","negative_share","neutral_share")]

# Default live ranking excludes news sentiment until timestamped, point-in-time
# coverage is validated. Sentiment remains available for ablation research.
PRODUCTION_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c not in SENTIMENT_FEATURES]


def walk_forward_splits(df, date_col="Date", n_splits=5, test_size_days=40, embargo_days=1):
    """Expanding chronological folds; removes the immediately preceding
    embargo dates from training to reduce label overlap/close-to-close leakage."""
    dates=np.array(sorted(pd.to_datetime(df[date_col]).dropna().dt.normalize().unique()))
    for fold in range(n_splits):
        test_end=len(dates)-(n_splits-1-fold)*test_size_days
        test_start=test_end-test_size_days
        train_end=test_start-embargo_days
        if test_start<0 or train_end<=0 or test_end>len(dates): continue
        train_dates=set(dates[:train_end])
        test_dates=set(dates[test_start:test_end])
        date_series=pd.to_datetime(df[date_col]).dt.normalize()
        tr=np.flatnonzero(date_series.isin(train_dates).to_numpy())
        te=np.flatnonzero(date_series.isin(test_dates).to_numpy())
        if len(tr) and len(te): yield tr,te


def clean_numeric_features(X):
    X=X.copy()
    for c in X.columns: X[c]=pd.to_numeric(X[c],errors="coerce")
    X=X.replace([np.inf,-np.inf],np.nan)
    return X.mask(X.abs()>1e12,np.nan)


def _make_xgb():
    return XGBClassifier(n_estimators=350,max_depth=3,learning_rate=.025,
      subsample=.8,colsample_bytree=.75,min_child_weight=8,reg_lambda=5,
      reg_alpha=.15,gamma=.05,objective="binary:logistic",eval_metric="logloss",
      random_state=RANDOM_STATE,n_jobs=4)


def _metrics(y, p):
    p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6); y=np.asarray(y,dtype=int)
    pred=(p>=.5).astype(int)
    return {"accuracy":accuracy_score(y,pred),
      "balanced_accuracy":balanced_accuracy_score(y,pred),
      "precision":precision_score(y,pred,zero_division=0),
      "recall":recall_score(y,pred,zero_division=0),
      "f1":f1_score(y,pred,zero_division=0),
      "roc_auc":roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
      "pr_auc":average_precision_score(y,p) if len(np.unique(y))>1 else np.nan,
      "log_loss":log_loss(y,p,labels=[0,1]),
      "brier":brier_score_loss(y,p)}


def _prepare(df, target_col):
    required = {"Date", "ticker", target_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Training table is missing required columns: {sorted(missing)}")
    work = df.copy()
    work["Date"] = pd.to_datetime(work["Date"], errors="coerce")
    if "next_day_return" in work:
        work["next_day_return"] = pd.to_numeric(work["next_day_return"], errors="coerce")
        work = work.dropna(subset=["next_day_return"])
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[target_col, "Date", "ticker"])
    work = work[work[target_col].isin([0, 1])]
    duplicate_count = int(work.duplicated(["Date", "ticker"], keep="last").sum())
    if duplicate_count:
        warnings.warn(f"Removing {duplicate_count} duplicate ticker-date rows before training.", RuntimeWarning)
        work = work.drop_duplicates(["Date", "ticker"], keep="last")
    work = work.sort_values(["Date", "ticker"]).reset_index(drop=True)
    work[target_col] = work[target_col].astype(int)
    if work.empty or work[target_col].nunique() < 2:
        raise ValueError("Training data must contain both target classes and valid dated ticker rows.")
    return work


def run_ablation(df, feature_cols=FEATURE_COLUMNS, target_col="target_up",
                 n_splits=5,test_size_days=40):
    """Same folds/model for fair baseline-vs-news feature comparison."""
    work=_prepare(df,target_col)
    baseline=[c for c in feature_cols if c not in SENTIMENT_FEATURES]
    variants={"technical_fundamental":baseline,
              "plus_sentiment":list(feature_cols)}
    records=[]
    for variant,cols in variants.items():
      for fold,(tr,te) in enumerate(walk_forward_splits(work,n_splits=n_splits,
                                                        test_size_days=test_size_days)):
        xtr=clean_numeric_features(work.loc[tr,cols]); xte=clean_numeric_features(work.loc[te,cols])
        usable=xtr.columns[xtr.notna().any()]
        xtr=xtr[usable]; xte=xte[usable]
        if not len(usable): continue
        model=_make_xgb()
        model.fit(xtr,work.loc[tr,target_col])
        prob=model.predict_proba(xte)[:,1]
        m=_metrics(work.loc[te,target_col],prob)
        m.update({"variant":variant,"fold":fold,"n_train":len(tr),"n_test":len(te),
                  "test_start":str(work.loc[te,"Date"].min().date()),
                  "test_end":str(work.loc[te,"Date"].max().date())})
        records.append(m)
    return pd.DataFrame(records)


def train_and_evaluate(df, feature_cols=PRODUCTION_FEATURE_COLUMNS, target_col="target_up"):
    work=_prepare(df,target_col)
    records=[]; oof=[]
    for fold,(tr,te) in enumerate(walk_forward_splits(work)):
        xtr=clean_numeric_features(work.loc[tr,feature_cols]); xte=clean_numeric_features(work.loc[te,feature_cols])
        usable=xtr.columns[xtr.notna().any()]
        xtr=xtr[usable]; xte=xte[usable]
        if not len(usable): continue
        model=_make_xgb(); model.fit(xtr,work.loc[tr,target_col])
        prob=model.predict_proba(xte)[:,1]
        m=_metrics(work.loc[te,target_col],prob)
        m.update({"fold":fold,"n_train":len(tr),"n_test":len(te)})
        records.append(m)
        for idx,p in zip(te,prob):
            row=work.loc[idx,["Date","ticker",target_col]]
            oof.append({"Date":row["Date"],"ticker":row["ticker"],"y_true":int(row[target_col]),
                        "prob_up":float(p),"fold":fold})
        print(f"Fold {fold}: AUC={m['roc_auc']:.3f} BAcc={m['balanced_accuracy']:.3f} "
              f"PR-AUC={m['pr_auc']:.3f} Brier={m['brier']:.4f} n={len(te)}")
    metrics=pd.DataFrame(records)
    oof_df=pd.DataFrame(oof)
    if metrics.empty: raise ValueError("No valid walk-forward folds. Check history/fold parameters.")
    pooled=_metrics(oof_df.y_true,oof_df.prob_up)
    print("\\nFold mean (mean ± std):")
    for col in ["accuracy","balanced_accuracy","roc_auc","pr_auc","log_loss","brier"]:
        print(f"  {col}: {metrics[col].mean():.4f} ± {metrics[col].std(ddof=1):.4f}")
    print("Pooled OOF:",json.dumps(pooled,indent=2))
    # Save artifacts for reproducible diagnostics.
    os.makedirs(MODELS_DIR,exist_ok=True)
    metrics.to_csv(os.path.join(MODELS_DIR,"walk_forward_metrics.csv"),index=False)
    oof_df.to_csv(os.path.join(MODELS_DIR,"oof_predictions.csv"),index=False)
    with open(os.path.join(MODELS_DIR,"oof_summary.json"),"w") as f: json.dump(pooled,f,indent=2)
    # Train final production estimator on all rows, strictly after reporting OOF.
    X=clean_numeric_features(work[feature_cols]); usable=X.columns[X.notna().any()]
    X=X[usable]
    final=_make_xgb(); final.fit(X,work[target_col])
    # XGBoost exposes feature_names_in_ as a read-only property after fit.
    # Persist estimator and exact feature list together in a wrapper artifact.
    final_bundle={"model": final, "features": list(usable)}
    joblib.dump(final_bundle, os.path.join(MODELS_DIR, "classifier_bundle.pkl"))
    return final_bundle,metrics


def predict_latest(model,df,feature_cols=PRODUCTION_FEATURE_COLUMNS,top_n=5):
    work=df.copy(); work["Date"]=pd.to_datetime(work["Date"])
    latest=work.sort_values("Date").groupby("ticker").tail(1).copy()
    if isinstance(model,dict):
        estimator=model["model"]; cols=list(model["features"])
    else:
        estimator=model; cols=list(getattr(model,"feature_names_in_",feature_cols))
    X=clean_numeric_features(latest[cols])
    latest["prob_up"]=estimator.predict_proba(X)[:,1]
    ranked=latest.sort_values("prob_up",ascending=False)
    show=[c for c in ["ticker","Date","prob_up","rsi_14","macd_diff","sentiment_score","news_count"] if c in ranked]
    return ranked[show].head(top_n)


def main():
    path=os.path.join(DATA_PROCESSED,"features.csv")
    if not os.path.exists(path): raise FileNotFoundError(f"{path} missing; run feature build first")
    df=pd.read_csv(path)
    ab=run_ablation(df)
    os.makedirs(MODELS_DIR,exist_ok=True)
    ab.to_csv(os.path.join(MODELS_DIR,"sentiment_ablation.csv"),index=False)
    print("\\nAblation fold means:")
    print(ab.groupby("variant")[["roc_auc","pr_auc","balanced_accuracy","brier"]].mean().to_string())
    model,metrics=train_and_evaluate(df)
    joblib.dump(model,os.path.join(MODELS_DIR,"xgb_model.pkl"))
    print("\\nToday's ranked candidates:")
    print(predict_latest(model,df).to_string(index=False))


if __name__=="__main__": main()
