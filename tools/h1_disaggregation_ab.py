import json
from pathlib import Path
import numpy as np, pandas as pd, yaml
from ml.features import load_config as load_horizons, resolve_metric_column
from ml.hierarchical import _columns, _promo_mask

SEED=42

def wape(y,yp):
    den=np.abs(y).sum(); return float(np.abs(yp-y).sum()/den) if den else float('nan')
def bias(y,yp):
    den=np.abs(y).sum(); return float((yp-y).sum()/den) if den else float('nan')

def bucket_zero_share(v):
    if pd.isna(v): return 'не указано'
    v=float(v)
    if v==0.0: return '0% (no zeros)'
    if v<=0.3: return '(0-30%]'
    if v<=0.6: return '(30-60%]'
    return '(60-100%]'

def eval_segments(comp, seg_col, name):
    out=[]
    for val,sub in comp.groupby(seg_col):
        out.append({'segment':name,'value':str(val),'rows':int(len(sub)),'sum_abs_y':float(sub['y_true'].abs().sum()),'wape':wape(sub['y_true'],sub['y_pred_disagg']),'bias':bias(sub['y_true'],sub['y_pred_disagg'])})
    return sorted(out,key=lambda x:-x['sum_abs_y'])

def load_all():
    a=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    b=pd.read_parquet('data/models/dafad8731afe/fold_predictions.parquet')
    for df in (a,b):
        df['Дата']=pd.to_datetime(df['Дата'])
        for c in ['Клиент','Номенклатура','Адрес доставки']: df[c]=df[c].astype(str).str.strip()
    # A aggregated
    agg=a.groupby(['Номенклатура','Дата','fold'],dropna=False).agg(y_true=('y_true','sum'),y_pred=('y_pred','sum')).reset_index()
    horizons=load_horizons(); cfg=yaml.safe_load(open('configs/exp_h1_sku_weekly.yaml',encoding='utf-8'))
    metric=cfg['data'].get('metric','units')
    cols=_columns(horizons); date_col=cols['date']; promo_col=cols['promo']; target=resolve_metric_column(metric,cfg)
    raw=pd.read_parquet(cfg['data']['input'])
    raw[date_col]=pd.to_datetime(raw[date_col],errors='coerce')
    raw[target]=pd.to_numeric(raw[target],errors='coerce').fillna(0.0)
    raw=raw[(raw[date_col].notna())&(raw[date_col]<=pd.Timestamp('2024-12-30').normalize())]
    raw=raw[~_promo_mask(raw[promo_col])].copy()
    for c in ['Клиент','Номенклатура','Адрес доставки']: raw[c]=raw[c].astype(str).str.strip()
    return a,b,agg,raw,date_col,target

def build_shares(raw,date_col,target,train_end,truth_keys,mode='static',window_weeks=26):
    grp=['Номенклатура','Клиент','Адрес доставки']
    hist=raw[raw[date_col]<=train_end].copy()
    if mode=='recency':
        hist=hist[hist[date_col] > train_end - pd.Timedelta(weeks=window_weeks)].copy()
        if hist.empty: hist=raw[raw[date_col]<=train_end].copy()
    # static/recency: global per SKU
    sku_total=hist.groupby('Номенклатура')[target].sum().rename('sku_total')
    detail=hist.groupby(grp)[target].sum().reset_index(name='y_hist')
    detail=detail.merge(sku_total,on='Номенклатура',how='left')
    detail['share']=np.where(detail['sku_total']>0, detail['y_hist']/detail['sku_total'], 0.0)
    ss=detail.groupby('Номенклатура')['share'].transform('sum')
    detail['share']=np.where(ss>0, detail['share']/ss, 0.0)
    return detail[grp+['share']]

def build_seasonal_shares(raw,date_col,target,train_end,truth_keys,shrink_k=4):
    grp=['Номенклатура','Клиент','Адрес доставки']
    hist=raw[raw[date_col]<=train_end].copy()
    hist['_month']=hist[date_col].dt.month
    # global shares
    sku_total=hist.groupby('Номенклатура')[target].sum().rename('sku_total')
    g=hist.groupby(grp)[target].sum().reset_index(name='y_hist')
    g=g.merge(sku_total,on='Номенклатура',how='left')
    g['share_global']=np.where(g['sku_total']>0,g['y_hist']/g['sku_total'],0.0)
    ss=g.groupby('Номенклатура')['share_global'].transform('sum')
    g['share_global']=np.where(ss>0,g['share_global']/ss,0.0)
    # monthly shares with shrinkage
    sku_month=hist.groupby(['Номенклатура','_month'])[target].sum().rename('sku_month_total').reset_index()
    m=hist.groupby(grp+['_month'])[target].sum().reset_index(name='y_hist_m')
    m=m.merge(sku_month,on=['Номенклатура','_month'],how='left')
    m['share_m']=np.where(m['sku_month_total']>0,m['y_hist_m']/m['sku_month_total'],0.0)
    # count obs per sku-month
    nobs=hist.groupby(['Номенклатура','_month']).size().rename('nobs').reset_index()
    m=m.merge(nobs,on=['Номенклатура','_month'],how='left')
    m=m.merge(g[grp+['share_global']],on=grp,how='left')
    m['share_global']=m['share_global'].fillna(0.0)
    lam=m['nobs']/(m['nobs']+shrink_k)
    m['share']=lam*m['share_m']+(1-lam)*m['share_global']
    # normalize per sku-month
    ss=m.groupby(['Номенклатура','_month'])['share'].transform('sum')
    m['share']=np.where(ss>0,m['share']/ss,m['share'])
    return m[grp+['_month','share']], g[grp+['share_global']]

def disagg_one(bpred, raw,date_col,target,truth_detail,mode):
    folds={1:{'train_end':pd.Timestamp('2024-10-08')},2:{'train_end':pd.Timestamp('2024-10-15')},3:{'train_end':pd.Timestamp('2024-10-22')},4:{'train_end':pd.Timestamp('2024-10-29')}}
    key=['Номенклатура','Клиент','Адрес доставки','Дата','fold']
    grp=['Номенклатура','Клиент','Адрес доставки']
    parts=[]
    for fold,meta in folds.items():
        train_end=meta['train_end']
        truth_keys=truth_detail[truth_detail['fold']==fold][key].drop_duplicates()
        bf=bpred[bpred['fold']==fold][['Номенклатура','Дата','fold','y_pred']].copy()
        grid=bf.merge(truth_keys,on=['Номенклатура','Дата','fold'],how='left')
        if mode in ('static','recency'):
            shares=build_shares(raw,date_col,target,train_end,truth_keys,mode=mode,window_weeks=26)
            grid=grid.merge(shares,on=grp,how='left')
        elif mode=='seasonal_shrinkage':
            mshares,gshares=build_seasonal_shares(raw,date_col,target,train_end,truth_keys,shrink_k=4)
            grid['_month']=grid['Дата'].dt.month
            grid=grid.merge(mshares,on=grp+['_month'],how='left')
            grid=grid.merge(gshares.rename(columns={'share_global':'share_fb'}),on=grp,how='left')
            grid['share']=grid['share'].fillna(grid['share_fb'])
            grid=grid.drop(columns=['_month','share_fb'])
        elif mode=='dense_tail_route':
            # static shares but for tail (high zero_share) use global SKU share; for dense use recency
            shares_static=build_shares(raw,date_col,target,train_end,truth_keys,mode='static')
            shares_rec=build_shares(raw,date_col,target,train_end,truth_keys,mode='recency')
            # compute zero_share per SKU from train
            hist=raw[raw[date_col]<=train_end]
            sku_zero=hist.groupby('Номенклатура')[target].apply(lambda s: float((pd.to_numeric(s,errors='coerce').fillna(0)==0).mean())).rename('sku_zero_share')
            grid=grid.merge(shares_static.rename(columns={'share':'share_static'}),on=grp,how='left')
            grid=grid.merge(shares_rec.rename(columns={'share':'share_rec'}),on=grp,how='left')
            grid=grid.merge(sku_zero,on='Номенклатура',how='left')
            grid['share']=np.where(grid['sku_zero_share'].fillna(1.0)<=0.3, grid['share_rec'], grid['share_static'])
            grid=grid.drop(columns=['share_static','share_rec','sku_zero_share'])
        else:
            raise ValueError(mode)
        grid['share']=pd.to_numeric(grid['share'],errors='coerce')
        no_any=grid.groupby(['Номенклатура','Дата','fold'])['share'].transform(lambda s: s.notna().any() and (s.fillna(0)>0).any())
        # fallback uniform
        if (~no_any).any():
            grid.loc[~no_any,'share']=1.0
        grid['share']=grid['share'].fillna(0.0)
        ss=grid.groupby(['Номенклатура','Дата','fold'])['share'].transform('sum')
        grid['share']=np.where(ss>0, grid['share']/ss, 0.0)
        grid['y_pred_disagg']=grid['y_pred']*grid['share']
        parts.append(grid[key+['y_pred_disagg']])
    pred=pd.concat(parts,ignore_index=True)
    truth=truth_detail[key+['y_true','Категория','Канал продаж']].copy()
    # add ABC/zero_share from train? easier use 523's precomputed in panel_passport logic not available; compute simple zero_share from 523 features
    feat523=pd.read_parquet('data/models/523fd779c764/features.parquet')
    for c in ['Клиент','Номенклатура','Адрес доставки']: feat523[c]=feat523[c].astype(str).str.strip()
    zeros=feat523.groupby(grp,sort=False)['y'].apply(lambda v: float((pd.to_numeric(v,errors='coerce').fillna(0)==0).mean())).rename('zero_share').reset_index()
    truth=truth.merge(zeros,on=grp,how='left')
    truth['zero_share_bucket']=truth['zero_share'].map(bucket_zero_share)
    # ABC proxy from 523 by sum_y per series across all folds? need train-only per fold ideally; but for report use overall 523 truth (known limitation)
    sku_sum=truth.groupby('Номенклатура')['y_true'].sum().sort_values(ascending=False)
    cum=sku_sum.cumsum()/sku_sum.sum()
    abc=cum.map(lambda v: 'A' if v<=0.8 else ('B' if v<=0.95 else 'C')).rename('ABC')
    truth=truth.merge(abc,on='Номенклатура',how='left')
    comp=truth.merge(pred,on=key,how='left')
    comp['y_pred_disagg']=pd.to_numeric(comp['y_pred_disagg'],errors='coerce').fillna(0.0)
    # control
    chk=comp.groupby(['Номенклатура','Дата','fold'])['y_pred_disagg'].sum().reset_index()
    chk2=bpred.groupby(['Номенклатура','Дата','fold'])['y_pred'].sum().reset_index()
    m=chk.merge(chk2,on=['Номенклатура','Дата','fold'],how='outer').fillna(0.0)
    maxdiff=float(np.abs(m['y_pred_disagg']-m['y_pred']).max())
    res={'mode':mode,'rows':int(len(comp)),'wape':wape(comp['y_true'],comp['y_pred_disagg']),'bias':bias(comp['y_true'],comp['y_pred_disagg']),'max_abs_sum_preservation_diff':maxdiff,'sum_preserved':maxdiff<1e-6,
         'by_ABC':eval_segments(comp,'ABC','ABC'),'by_zero_share':eval_segments(comp,'zero_share_bucket','zero_share_4bucket'),'by_channel':eval_segments(comp,'Канал продаж','channel')}
    return res

def main():
    a,b,agg,raw,date_col,target=load_all()
    truth=a.copy()
    results=[]
    for mode in ['static','recency','seasonal_shrinkage','dense_tail_route']:
        for name,pred in [('A_posthoc',agg),('B_retrain',b)]:
            r=disagg_one(pred,raw,date_col,target,truth,mode)
            r['model']=name
            results.append(r)
            print(name,mode,'wape',r['wape'],'sum_preserved',r['sum_preserved'])
    out={'step':'disaggregation_ab','baseline_523_detail_wape':0.6238925804987426,'note':'ABC is computed on overall 523 truth (proxy, not train-only per fold) [ОГРАНИЧЕНИЕ]. Zero-share from 523 features overall. Shares are train-only.','results':results}
    Path('reports/h1_sku_weekly/disaggregation_ab.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ok')

if __name__=='__main__':
    main()
