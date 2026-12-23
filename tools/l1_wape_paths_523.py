"""Evaluate no-new-data WAPE improvement paths on 523 fold predictions (read-only)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED=42
N_BOOT=2000
TRAIN_ENDS={1:'2024-10-08',2:'2024-10-15',3:'2024-10-22',4:'2024-10-29'}
TEST_STARTS={1:'2024-10-16',2:'2024-10-23',3:'2024-10-30',4:'2024-11-06'}

def wape(y,yp): den=np.abs(y).sum(); return float(np.abs(yp-y).sum()/den) if den else float('nan')
def bias(y,yp): den=np.abs(y).sum(); return float((yp-y).sum()/den) if den else float('nan')

def bucket_zero_share(v):
    if pd.isna(v): return 'не указано'
    v=float(v)
    if v==0.0: return '0% (no zeros)'
    if v<=0.3: return '(0-30%]'
    if v<=0.6: return '(30-60%]'
    return '(60-100%]'

def load():
    p=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    f=pd.read_parquet('data/models/523fd779c764/features.parquet')
    for df in (p,f):
        for c in ['Клиент','Номенклатура','Адрес доставки']: 
            if c in df: df[c]=df[c].astype(str).str.strip()
        if 'Дата' in df: df['Дата']=pd.to_datetime(df['Дата'])
    return p,f

def add_meta(pred, feat):
    keys=['Клиент','Номенклатура','Адрес доставки']
    # zero_share from train history per series overall (proxy) and per fold-train
    feat=feat.copy(); feat['y']=pd.to_numeric(feat['y'],errors='coerce').fillna(0.0)
    overall_zero=feat.groupby(keys)['y'].apply(lambda s: float((s==0).mean())).rename('zero_share_overall')
    pred=pred.merge(overall_zero.reset_index(),on=keys,how='left')
    pred['zero_share_bucket']=pred['zero_share_overall'].map(bucket_zero_share)
    # ABC by overall train sum in features
    sku_sum=feat.groupby('Номенклатура')['y'].sum().sort_values(ascending=False)
    cum=sku_sum.cumsum()/max(sku_sum.sum(),1e-9)
    abc=cum.map(lambda v:'A' if v<=0.8 else ('B' if v<=0.95 else 'C')).rename('ABC')
    pred=pred.merge(abc,on='Номенклатура',how='left')
    # horizon
    hw=np.zeros(len(pred),dtype=int)
    for fold,ts in TEST_STARTS.items():
        m=pred['fold']==fold
        hw[m.values]=((pred.loc[m,'Дата']-pd.Timestamp(ts)).dt.days//7+1).to_numpy()
    pred['horizon_week']=hw
    pred['series_key']=pred['Клиент']+'||'+pred['Номенклатура']+'||'+pred['Адрес доставки']
    pred['cluster']=pred['series_key']+'||'+pred['fold'].astype(str)
    return pred

def eval_df(df, col='y_pred'):
    y=df['y_true'].to_numpy(float); yp=df[col].to_numpy(float)
    return {'rows':int(len(df)),'sum_abs_y':float(np.abs(y).sum()),'wape':wape(y,yp),'bias':bias(y,yp)}

def bootstrap_delta(df, col_a, col_b, n=N_BOOT, seed=SEED):
    # delta = WAPE(col_a)-WAPE(col_b) positive means b better
    rng=np.random.default_rng(seed)
    clusters=df['cluster'].drop_duplicates().to_numpy(); k=len(clusters)
    deltas=[]
    for _ in range(n):
        samp=rng.choice(clusters,size=k,replace=True)
        uniq,cnts=np.unique(samp,return_counts=True); cmap=dict(zip(uniq,cnts))
        sub=df[df['cluster'].isin(cmap)]
        w=sub['cluster'].map(cmap).astype(float).to_numpy()
        y=sub['y_true'].to_numpy(float); ya=sub[col_a].to_numpy(float); yb=sub[col_b].to_numpy(float)
        den=(np.abs(y)*w).sum()
        wa=float((np.abs(ya-y)*w).sum()/den); wb=float((np.abs(yb-y)*w).sum()/den)
        deltas.append(wa-wb)
    arr=np.array(deltas)
    return {'delta_wape_a_minus_b':float(wape(df['y_true'],df[col_a])-wape(df['y_true'],df[col_b])),'ci95':[float(np.quantile(arr,0.025)),float(np.quantile(arr,0.975))],'share_b_better':float(np.mean(arr>0))}

def segmented_bias_correction(pred):
    # factor from previous folds only (train folds) per segment; fold 1 uses global from fold1? no leakage: use only earlier folds.
    seg='zero_share_bucket'
    out=pred.copy(); out['y_pred_seg_biascorr']=out['y_pred']
    for fold in sorted(out['fold'].unique()):
        test_mask=out['fold']==fold
        prev=out[out['fold']<fold]
        if prev.empty:
            # no previous fold: use no correction (safe)
            factors={}
            global_factor=1.0
        else:
            factors={}
            for v,sub in prev.groupby(seg):
                den=float(sub['y_pred'].sum())
                factors[v]=float(sub['y_true'].sum()/den) if den>0 else 1.0
            gden=float(prev['y_pred'].sum()); global_factor=float(prev['y_true'].sum()/gden) if gden>0 else 1.0
        # apply with clipping guardrail
        def f(row):
            fac=factors.get(row[seg], global_factor)
            fac=float(np.clip(fac,0.5,1.5))
            return row['y_pred']*fac
        out.loc[test_mask,'y_pred_seg_biascorr']=out.loc[test_mask].apply(f,axis=1)
    return out

def dense_tail_route(pred):
    out=pred.copy()
    # route: dense core keeps model; tail (zero_share 60-100%) uses blend with naive baseline from fold_prediction? we have y_baseline in fold_predictions? yes
    has_base='y_baseline' in out.columns
    out['y_pred_route']=out['y_pred']
    tail_mask=out['zero_share_bucket'].eq('(60-100%]')
    dense_mask=out['zero_share_bucket'].isin(['0% (no zeros)','(0-30%]'])
    mid_mask=out['zero_share_bucket'].eq('(30-60%]')
    # conservative: tail -> average(model, baseline) if baseline exists else model*0.9
    if has_base:
        out.loc[tail_mask,'y_pred_route']=0.5*out.loc[tail_mask,'y_pred']+0.5*out.loc[tail_mask,'y_baseline'].fillna(0.0)
        out.loc[mid_mask,'y_pred_route']=0.75*out.loc[mid_mask,'y_pred']+0.25*out.loc[mid_mask,'y_baseline'].fillna(0.0)
    else:
        out.loc[tail_mask,'y_pred_route']=out.loc[tail_mask,'y_pred']*0.9
    return out

def main():
    pred,feat=load()
    pred=add_meta(pred,feat)
    base=eval_df(pred,'y_pred')
    pred=segmented_bias_correction(pred)
    pred=dense_tail_route(pred)
    res={'base':base}
    for name,col in [('seg_biascorr_guarded','y_pred_seg_biascorr'),('dense_tail_route','y_pred_route')]:
        res[name]=eval_df(pred,col)
        res[name]['bootstrap_vs_base']=bootstrap_delta(pred,'y_pred',col)
        # by bucket
        rows=[]
        for bkt,sub in pred.groupby('zero_share_bucket'):
            rows.append({'bucket':bkt,'sum_abs_y':float(sub['y_true'].abs().sum()),'base_wape':wape(sub['y_true'],sub['y_pred']),'new_wape':wape(sub['y_true'],sub[col]),'base_bias':bias(sub['y_true'],sub['y_pred']),'new_bias':bias(sub['y_true'],sub[col])})
        res[name]['by_zero_share_bucket']=sorted(rows,key=lambda x:-x['sum_abs_y'])
    Path('reports/l1_wape_paths_523fd779c764').mkdir(parents=True,exist_ok=True)
    Path('reports/l1_wape_paths_523fd779c764/paths_eval.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:(v['wape'] if isinstance(v,dict) and 'wape' in v else v) for k,v in res.items()},ensure_ascii=False))

if __name__=='__main__':
    main()
