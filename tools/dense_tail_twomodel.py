"""Two-model dense/tail routing experiment on same 523 data (read-only inputs)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from ml.features import DATE, make_feature_matrix

SEED=42
RUN='523fd779c764'
KEYS=['Клиент','Номенклатура','Адрес доставки']

def wape(y,yp): den=np.abs(y).sum(); return float(np.abs(yp-y).sum()/den) if den else float('nan')
def bias(y,yp): den=np.abs(y).sum(); return float((yp-y).sum()/den) if den else float('nan')

def series_key(df):
    return df[KEYS[0]].astype(str)+'||'+df[KEYS[1]].astype(str)+'||'+df[KEYS[2]].astype(str)

def train_model(train, test, feature_cols, cat_cols, target='y_nonpromo'):
    Xtr=make_feature_matrix(train, feature_cols, cat_cols)
    Xte=make_feature_matrix(test, feature_cols, cat_cols)
    y=pd.to_numeric(train[target],errors='coerce').fillna(0.0).to_numpy(float)
    ds=lgb.Dataset(Xtr,label=y,categorical_feature=[c for c in cat_cols if c in Xtr.columns],free_raw_data=False)
    params={'objective':'regression_l1','learning_rate':0.02,'num_leaves':31,'min_child_samples':10,'subsample':0.8,'colsample_bytree':0.8,'seed':SEED,'bagging_seed':SEED,'feature_fraction_seed':SEED,'verbosity':-1,'bagging_freq':1,'deterministic':True,'force_row_wise':True}
    model=lgb.train(params, ds, num_boost_round=600)
    pred=np.clip(np.asarray(model.predict(Xte),dtype=float),0.0,None)
    return pred

def main():
    base=Path(f'data/models/{RUN}')
    feat=pd.read_parquet(base/'features.parquet')
    folds=json.loads((base/'folds.json').read_text())['folds']
    pred523=pd.read_parquet(base/'fold_predictions.parquet')
    meta=json.loads((base/'metadata.json').read_text())
    feature_cols=[c for c in meta.get('feature_columns',[]) if c in feat.columns]
    cat_cols=[c for c in meta.get('categorical_features',[]) if c in feature_cols]
    for c in KEYS: feat[c]=feat[c].astype(str).str.strip()
    feat[DATE]=pd.to_datetime(feat[DATE])
    feat['series_key']=series_key(feat)
    target='y_nonpromo' if 'y_nonpromo' in feat.columns else 'y'
    feat[target]=pd.to_numeric(feat[target],errors='coerce').fillna(0.0)

    rows=[]
    for fold in folds:
        fnum=int(fold['fold'])
        tr=feat[(feat[DATE]>=pd.Timestamp(fold['train_start']))&(feat[DATE]<=pd.Timestamp(fold['train_end']))].copy()
        te=feat[(feat[DATE]>=pd.Timestamp(fold['test_start']))&(feat[DATE]<=pd.Timestamp(fold['test_end']))].copy()
        if tr.empty or te.empty: continue
        # train-only zero_share per series
        zs=tr.groupby('series_key')[target].apply(lambda s: float((pd.to_numeric(s,errors='coerce').fillna(0)==0).mean())).rename('zs_train')
        tr=tr.merge(zs,on='series_key',how='left')
        te=te.merge(zs,on='series_key',how='left')
        te['zs_train']=te['zs_train'].fillna(1.0)
        # define dense/tail
        te['segment']=np.where(te['zs_train']<=0.3,'dense','tail')
        tr['segment']=np.where(tr['zs_train']<=0.3,'dense','tail')
        # global model
        pred_global=train_model(tr,te,feature_cols,cat_cols,target)
        # two-model
        pred_2m=np.zeros(len(te),dtype=float)
        for seg in ['dense','tail']:
            tr_s=tr[tr['segment']==seg]
            te_mask=te['segment']==seg
            te_s=te[te_mask]
            if te_s.empty: continue
            # fallback to global if too small
            if len(tr_s)<500 or tr_s[target].abs().sum()==0:
                pred_2m[te_mask.values]=pred_global[te_mask.values]
                continue
            pred_2m[te_mask.values]=train_model(tr_s,te_s,feature_cols,cat_cols,target)
        out=te[[*KEYS,DATE,'series_key','segment','zs_train']].copy()
        out['fold']=fnum
        out['y_true']=pd.to_numeric(te[target],errors='coerce').fillna(0.0).to_numpy()
        out['y_pred_global']=pred_global
        out['y_pred_2m']=pred_2m
        rows.append(out)
        print('fold',fnum,'rows',len(out),'dense',int((out['segment']=='dense').sum()),'tail',int((out['segment']=='tail').sum()))
    res=pd.concat(rows,ignore_index=True)
    # align with 523 baseline predictions for reference
    base=pred523[[*KEYS,DATE,'fold','y_pred']].copy()
    for c in KEYS: base[c]=base[c].astype(str).str.strip()
    base[DATE]=pd.to_datetime(base[DATE])
    res=res.merge(base.rename(columns={'y_pred':'y_pred_523'}),on=[*KEYS,DATE,'fold'],how='left')
    summary={}
    for name in ['y_pred_523','y_pred_global','y_pred_2m']:
        if name not in res: continue
        sub=res.dropna(subset=[name]).copy()
        summary[name]={'pooled_wape':wape(sub['y_true'],sub[name]),'bias':bias(sub['y_true'],sub[name]),'rows':int(len(sub))}
        by=[]
        for seg,ss in sub.groupby('segment'):
            by.append({'segment':seg,'rows':int(len(ss)),'sum_abs_y':float(ss['y_true'].abs().sum()),'wape':wape(ss['y_true'],ss[name]),'bias':bias(ss['y_true'],ss[name])})
        summary[name]['by_segment']=by
    Path('reports/dense_tail_twomodel_523').mkdir(parents=True,exist_ok=True)
    Path('reports/dense_tail_twomodel_523/result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
    main()
