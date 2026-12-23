"""L1 baseline suite: compare simple rules to 523 on identical rows. Read-only inputs."""
from __future__ import annotations

import json, math
from pathlib import Path
import numpy as np
import pandas as pd

from ml.baseline_rules import (
    croston, in_sample_naive_lag1_mae, moving_average, moving_median, naive_last, seasonal_naive, tsb,
)

SEED = 42
N_BOOT = 2000
M_SEASONAL = 52  # weekly, confirmed by user
TRAIN_ENDS = {1:'2024-10-08',2:'2024-10-15',3:'2024-10-22',4:'2024-10-29'}
TEST_STARTS = {1:'2024-10-16',2:'2024-10-23',3:'2024-10-30',4:'2024-11-06'}

def wape(y,yp):
    den=np.abs(y).sum(); return float(np.abs(yp-y).sum()/den) if den else float('nan')
def bias(y,yp):
    den=np.abs(y).sum(); return float((yp-y).sum()/den) if den else float('nan')
def mae(y,yp): return float(np.mean(np.abs(y-yp)))
def rmse(y,yp): return float(np.sqrt(np.mean((y-yp)**2)))

def load():
    p=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    f=pd.read_parquet('data/models/523fd779c764/features.parquet')
    folds=json.loads(Path('data/models/523fd779c764/folds.json').read_text())['folds']
    for df in (p,f):
        for c in ['Клиент','Номенклатура','Адрес доставки']: df[c]=df[c].astype(str).str.strip()
        df['Дата']=pd.to_datetime(df['Дата'])
    return p,f,folds

def add_horizon(p):
    p=p.copy()
    hw=np.zeros(len(p),dtype=int)
    for fold,ts in TEST_STARTS.items():
        m=p['fold']==fold
        hw[m.values]=((p.loc[m,'Дата']-pd.Timestamp(ts)).dt.days//7+1).to_numpy()
    p['horizon_week']=hw
    return p

def build_history(features):
    # use y (target used in training panel)
    h=features[['Номенклатура','Клиент','Адрес доставки','Дата','y']].copy()
    h['y']=pd.to_numeric(h['y'],errors='coerce').fillna(0.0)
    h=h.sort_values(['Клиент','Номенклатура','Адрес доставки','Дата'])
    return h

def series_key(df):
    return df['Клиент']+'||'+df['Номенклатура']+'||'+df['Адрес доставки']

def predict_rules(preds, hist):
    # preds: fold_predictions rows
    out=preds.copy()
    out['series_key']=series_key(out)
    hist=hist.copy(); hist['series_key']=series_key(hist)
    # pregroup
    grouped={k:g.sort_values('Дата') for k,g in hist.groupby('series_key',sort=False)}
    # precompute train-only per fold for speed
    train_cache={}
    for fold,te in TRAIN_ENDS.items():
        te_ts=pd.Timestamp(te)
        for k,g in grouped.items():
            train=g[g['Дата']<=te_ts]
            train_cache[(k,fold)]=train
    # predictions
    cols=['pred_naive_last','pred_snaive_52','pred_ma4','pred_ma8','pred_med4','pred_med8','pred_croston','pred_sba','pred_tsb']
    for c in cols: out[c]=0.0
    out['fallback_snaive']=False
    out['fallback_no_history']=False
    # iterate rows (manageable 9587)
    for idx,row in out.iterrows():
        k=row['series_key']; fold=int(row['fold'])
        train=train_cache.get((k,fold))
        if train is None or train.empty:
            for c in cols: out.at[idx,c]=0.0
            out.at[idx,'fallback_no_history']=True
            out.at[idx,'fallback_snaive']=True
            continue
        ty=train['y']; td=train['Дата']
        out.at[idx,'pred_naive_last']=naive_last(ty)
        sv,fb=seasonal_naive(td,ty,pd.Timestamp(row['Дата']),m=M_SEASONAL)
        out.at[idx,'pred_snaive_52']=sv
        out.at[idx,'fallback_snaive']=fb
        out.at[idx,'pred_ma4']=moving_average(ty,4)
        out.at[idx,'pred_ma8']=moving_average(ty,8)
        out.at[idx,'pred_med4']=moving_median(ty,4)
        out.at[idx,'pred_med8']=moving_median(ty,8)
        out.at[idx,'pred_croston']=croston(ty,0.1,False)
        out.at[idx,'pred_sba']=croston(ty,0.1,True)
        out.at[idx,'pred_tsb']=tsb(ty,0.1,0.1)
    return out

def eval_rule(df, pred_col, model_col='y_pred'):
    y=df['y_true'].to_numpy(dtype=float); yp=df[pred_col].to_numpy(dtype=float); ym=df[model_col].to_numpy(dtype=float)
    return {
        'rows':int(len(df)),'sum_abs_y':float(np.abs(y).sum()),
        'wape':wape(y,yp),'bias':bias(y,yp),'mae':mae(y,yp),'rmse':rmse(y,yp),
        'model_wape':wape(y,ym),'model_bias':bias(y,ym),'delta_wape_vs_model':wape(y,yp)-wape(y,ym),
    }

def bootstrap_ci(df, pred_col, model_col='y_pred', n=N_BOOT, seed=SEED):
    rng=np.random.default_rng(seed)
    clusters=df['cluster'].drop_duplicates().to_numpy(); k=len(clusters)
    deltas=[]; wp=[]; wm=[]
    for _ in range(n):
        samp=rng.choice(clusters,size=k,replace=True)
        uniq,cnts=np.unique(samp,return_counts=True); cmap=dict(zip(uniq.tolist(),cnts.tolist()))
        sub=df[df['cluster'].isin(cmap)].copy(); w=sub['cluster'].map(cmap).astype(float).to_numpy()
        y=sub['y_true'].to_numpy(dtype=float); yp=sub[pred_col].to_numpy(dtype=float); ym=sub[model_col].to_numpy(dtype=float)
        den=(np.abs(y)*w).sum()
        a=float((np.abs(yp-y)*w).sum()/den); b=float((np.abs(ym-y)*w).sum()/den)
        wp.append(a); wm.append(b); deltas.append(a-b)
    arr=np.array(deltas)
    return {
        'delta_wape_vs_model':float(np.mean(arr)),
        'delta_ci95':[float(np.quantile(arr,0.025)),float(np.quantile(arr,0.975))],
        'wape_ci95':[float(np.quantile(wp,0.025)),float(np.quantile(wp,0.975))],
        'n_boot':n,'seed':seed,'method':'paired cluster bootstrap (series_key×fold), weighted resample, percentile 95%'
    }

def main():
    preds,features,folds=load()
    preds=add_horizon(preds)
    hist=build_history(features)
    hist['series_key']=series_key(hist)
    out=predict_rules(preds,hist)
    out['cluster']=out['series_key']+'||'+out['fold'].astype(str)
    # coverage
    key_cols=['Клиент','Номенклатура','Адрес доставки','Дата','fold']
    dupes=int(out.duplicated(key_cols).sum())
    coverage={'rows':int(len(out)),'dupes_key':dupes,'missing_any_pred':int(out[['pred_naive_last','pred_snaive_52','pred_ma4','pred_croston','pred_tsb']].isna().any(axis=1).sum()),'fallback_snaive_count':int(out['fallback_snaive'].sum()),'fallback_no_history_count':int(out['fallback_no_history'].sum())}
    rules=[('model_y_pred','y_pred'),('naive_last','pred_naive_last'),('seasonal_naive_52w','pred_snaive_52'),('ma4','pred_ma4'),('ma8','pred_ma8'),('med4','pred_med4'),('med8','pred_med8'),('croston_0.1','pred_croston'),('sba_0.1','pred_sba'),('tsb_0.1_0.1','pred_tsb')]
    results=[]
    for name,col in rules:
        r=eval_rule(out,col,'y_pred')
        r['name']=name; r['col']=col
        if name!='model_y_pred':
            r['bootstrap']=bootstrap_ci(out,col,'y_pred')
        results.append(r)
    # MASE canonical for selected rules
    # compute scale per series-fold
    scales={}
    for fold,te in TRAIN_ENDS.items():
        te_ts=pd.Timestamp(te)
        for k,g in hist.groupby('series_key'):
            train=g[g['Дата']<=te_ts]['y']
            scales[(k,fold)]=in_sample_naive_lag1_mae(train)
    out['_mase_scale']=out.apply(lambda r: scales.get((r['series_key'],int(r['fold'])), np.nan), axis=1)
    valid=out[np.isfinite(out['_mase_scale'])&(out['_mase_scale']>0)].copy()
    invalid=out[~(np.isfinite(out['_mase_scale'])&(out['_mase_scale']>0))].copy()
    for r in results:
        col=r['col']
        r['mase_canonical_unweighted']=float((np.abs(valid['y_true']-valid[col])/valid['_mase_scale']).mean())
        r['mase_valid_rows']=int(len(valid)); r['mase_invalid_rows']=int(len(invalid)); r['mase_invalid_abs_y_mass']=float(invalid['y_true'].abs().sum())
    report={'baseline_run':'523fd779c764','m_seasonal':M_SEASONAL,'seed':SEED,'n_boot':N_BOOT,'coverage':coverage,'results':results,
            'notes':['Point-in-time: history <= fold train_end (from folds.json). Seasonal naive m=52w fallback naive_last.','Croston/SBA/TSB fixed alpha=0.1 beta=0.1 (working assumption, no train tuning in this script) [ОГРАНИЧЕНИЕ]. MA/Med windows fixed.','MASE denom = in-sample MAE naive lag-1 by train series; zero/invalid excluded.','No cross-level comparison; evaluated on identical 523 detail rows.']}
    Path('reports/l1_baselines_523fd779c764').mkdir(parents=True,exist_ok=True)
    Path('reports/l1_baselines_523fd779c764/baselines_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ok rows=',len(out))
    for r in results:
        print(r['name'],'wape',round(r['wape'],6),'delta',round(r.get('delta_wape_vs_model',0),6))

if __name__=='__main__':
    main()
