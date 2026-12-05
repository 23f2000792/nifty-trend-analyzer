"""
Cross-sectional relative-performance research track.

Target: next-session stock return minus same-date universe median return.
The estimator learns relative return magnitude (regression), then ranks the
universe daily. Evaluation is chronological and portfolio metrics are gross
of costs unless a cost assumption is supplied.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, TOP_N_PICKS, RANDOM_STATE
from src.features import FEATURE_COLUMNS
from src.model import walk_forward_splits, clean_numeric_features


def prepare_cross_section(df, min_names=8):
    d=df.copy()
    d["Date"]=pd.to_datetime(d["Date"],errors="coerce")
    d["next_day_return"]=pd.to_numeric(d["next_day_return"],errors="coerce")
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=["Date","ticker","next_day_return"])
    d=d.sort_values(["Date","ticker"]).reset_index(drop=True)
    daily=d.groupby("Date")["next_day_return"]
    d["relative_return"]=d["next_day_return"]-daily.transform("median")
    d["cross_section_rank"]=daily.rank(pct=True,method="average")
    d["target_top_quintile"]=(d["cross_section_rank"]>=.8).astype(int)
    counts=d.groupby("Date")["ticker"].transform("nunique")
    d=d[counts>=min_names].reset_index(drop=True)
    return d


def make_ranker():
    return XGBRegressor(n_estimators=400,max_depth=2,learning_rate=.025,
        subsample=.8,colsample_bytree=.75,min_child_weight=12,
        reg_lambda=8,reg_alpha=.25,gamma=.05,objective="reg:squarederror",
        random_state=RANDOM_STATE,n_jobs=4)


def _daily_portfolio_metrics(predictions, top_n=TOP_N_PICKS, cost_bps=10):
    daily=[]
    for date,g in predictions.groupby("Date"):
        g=g.sort_values("score",ascending=False)
        picks=g.head(min(top_n,len(g)))
        # Gross return from next-session realized return. Simple turnover proxy:
        # charge one-way cost per selected position each day; users can adjust.
        gross=float(picks["next_day_return"].mean())
        net=gross-cost_bps/10000.0
        universe=float(g["next_day_return"].mean())
        median=float(g["next_day_return"].median())
        ic=spearmanr(g["score"],g["next_day_return"]).statistic if len(g)>2 else np.nan
        daily.append({"Date":date,"topn_gross_return":gross,"topn_net_return":net,
                      "universe_equal_weight_return":universe,"universe_median_return":median,
                      "topn_excess_universe":gross-universe,"rank_ic":ic,
                      "n_universe":len(g),"n_selected":len(picks)})
    return pd.DataFrame(daily)


def summarize_daily(daily):
    if daily.empty: return {}
    def compounded(s): return float((1+s.fillna(0)).prod()-1)
    n=len(daily); ann=np.sqrt(252)
    r=daily["topn_net_return"].fillna(0)
    vol=r.std(ddof=1)
    curve=(1+r).cumprod()
    dd=(curve/curve.cummax()-1).min()
    return {
      "sessions":int(n),
      "top_n_net_total_return":compounded(r),
      "universe_total_return":compounded(daily["universe_equal_weight_return"]),
      "top_n_gross_total_return":compounded(daily["topn_gross_return"]),
      "mean_daily_excess_vs_universe":float(daily["topn_gross_return"].mean()-daily["universe_equal_weight_return"].mean()),
      "mean_rank_ic":float(daily["rank_ic"].mean()),
      "median_rank_ic":float(daily["rank_ic"].median()),
      "positive_rank_ic_fraction":float((daily["rank_ic"]>0).mean()),
      "annualized_sharpe_net":float(r.mean()/vol*ann) if vol and np.isfinite(vol) else None,
      "max_drawdown_net":float(dd),
      "cost_bps_per_day_assumed":10,
      "warning":"Gross/net results are research estimates; cost is a simple fixed daily haircut, not turnover-aware execution."
    }


def run_walk_forward(df, feature_cols=FEATURE_COLUMNS, n_splits=5, test_size_days=40,
                     top_n=TOP_N_PICKS, cost_bps=10):
    d=prepare_cross_section(df)
    records=[]; fold_rows=[]
    # Existing date splitter is expanding-window and yields positional indices.
    for fold,(tr,te) in enumerate(walk_forward_splits(d,n_splits=n_splits,
                                                       test_size_days=test_size_days)):
        train=d.iloc[tr].copy(); test=d.iloc[te].copy()
        # XGB does not natively impute; median imputation fit only on train.
        cols=[c for c in feature_cols if c in train.columns and c in test.columns]
        Xtr=clean_numeric_features(train[cols]); Xte=clean_numeric_features(test[cols])
        usable=Xtr.columns[Xtr.notna().any()]
        Xtr=Xtr[usable]; Xte=Xte[usable]
        if not len(usable): continue
        imputer=SimpleImputer(strategy="median")
        Xtr=imputer.fit_transform(Xtr); Xte=imputer.transform(Xte)
        model=make_ranker()
        model.fit(Xtr,train["relative_return"])
        test["score"]=model.predict(Xte)
        test["fold"]=fold
        fold_rows.append(test[["Date","ticker","next_day_return","relative_return","score","fold"]])
        dmetrics=_daily_portfolio_metrics(test,top_n=top_n,cost_bps=cost_bps)
        dmetrics["fold"]=fold
        records.append(dmetrics)
        print(f"Rank fold {fold}: mean daily rank-IC={dmetrics.rank_ic.mean():.4f}; "
              f"top-{top_n} mean excess vs universe={dmetrics.topn_excess_universe.mean():.5%}")
    if not fold_rows: raise ValueError("No valid cross-sectional folds; inspect dates and feature columns.")
    pred=pd.concat(fold_rows,ignore_index=True).sort_values(["Date","ticker"])
    daily=_daily_portfolio_metrics(pred,top_n=top_n,cost_bps=cost_bps)
    summary=summarize_daily(daily)
    os.makedirs(MODELS_DIR,exist_ok=True)
    pred.to_csv(os.path.join(MODELS_DIR,"rank_oof_predictions.csv"),index=False)
    daily.to_csv(os.path.join(MODELS_DIR,"rank_daily_portfolio.csv"),index=False)
    with open(os.path.join(MODELS_DIR,"rank_summary.json"),"w") as f: json.dump(summary,f,indent=2)
    print("\\nCross-sectional rank summary:")
    print(json.dumps(summary,indent=2))
    return pred,daily,summary


def train_final(df,feature_cols=FEATURE_COLUMNS):
    d=prepare_cross_section(df)
    cols=[c for c in feature_cols if c in d.columns]
    X=clean_numeric_features(d[cols]); usable=X.columns[X.notna().any()]
    imputer=SimpleImputer(strategy="median")
    Xi=imputer.fit_transform(X[usable])
    model=make_ranker(); model.fit(Xi,d["relative_return"])
    return model,imputer,list(usable)


def main():
    path=os.path.join(DATA_PROCESSED,"features.csv")
    if not os.path.exists(path): raise FileNotFoundError(path)
    df=pd.read_csv(path)
    run_walk_forward(df)
    model,imputer,cols=train_final(df)
    import joblib
    joblib.dump({"model":model,"imputer":imputer,"features":cols},
                os.path.join(MODELS_DIR,"cross_sectional_ranker.pkl"))
if __name__=="__main__": main()
