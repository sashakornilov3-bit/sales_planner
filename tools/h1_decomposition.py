"""Steps 2-4: A post-hoc, C baselines, MASE/relMAE, bootstrap CI. Read-only inputs."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np, pandas as pd

SEED=42
N_BOOT=2000

def wape(y,yp):
    den=np.abs(y).sum(); return float(np.abs(yp-y).sum()/den) if den else float('nan')
def bias(y,yp):
    den=np.abs(y).sum(); return float((yp-y).sum()/den) if den else float('nan')
def mae(y,yp): return float(np.abs(y-yp).mean())
def rmse(y,yp): return float(np.sqrt(np.mean((y-yp)**2)))
def relmae(y,yp,ybase):
    d=np.abs(y-ybase).mean(); return float(np.abs(y-yp).mean()/d) if d else float('nan')

def cluster_boot_delta(df, col_a, col_b, n=N_BOOT, seed=SEED):
    # df has y_true, col_a, col_b, cluster
    rng=np.random.default_rng(seed)
    clusters=df['cluster'].drop_duplicates().to_numpy()
    k=len(clusters)
    deltas=[]; was=[]; wbs=[]
    for _ in range(n):
        samp=rng.choice(clusters,size=k,replace=True)
        uniq,cnts=np.unique(samp,return_counts=True)
        cmap=dict(zip(uniq.tolist(),cnts.tolist()))
        sub=df[df['cluster'].isin(cmap)].copy()
        w=sub['cluster'].map(cmap).astype(float).to_numpy()
        y=sub['y_true'].to_numpy(); pa=sub[col_a].to_numpy(); pb=sub[col_b].to_numpy()
        den=(np.abs(y)*w).sum()
        wa=float((np.abs(pa-y)*w).sum()/den) if den else float('nan')
        wb=float((np.abs(pb-y)*w).sum()/den) if den else float('nan')
        was.append(wa); wbs.append(wb); deltas.append(wa-wb)
    arr=np.array(deltas); arr=arr[np.isfinite(arr)]
    wa_arr=np.array(was); wb_arr=np.array(wbs)
    return {
        'delta': float(wape(df['y_true'],df[col_a])-wape(df['y_true'],df[col_b])),
        'ci95':[float(np.quantile(arr,0.025)),float(np.quantile(arr,0.975))],
        'wape_a':float(wape(df['y_true'],df[col_a])),
        'wape_b':float(wape(df['y_true'],df[col_b])),
        'ci95_a':[float(np.quantile(wa_arr[np.isfinite(wa_arr)],0.025)),float(np.quantile(wa_arr[np.isfinite(wa_arr)],0.975))],
        'ci95_b':[float(np.quantile(wb_arr[np.isfinite(wb_arr)],0.025)),float(np.quantile(wb_arr[np.isfinite(wb_arr)],0.975))],
        'n_boot':n,'seed':seed,'method':'paired cluster bootstrap over (SKU,fold), weighted resample, percentile 95%'
    }

def load_523_agg():
    a=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    for c in ['Клиент','Номенклатура','Адрес доставки']: a[c]=a[c].astype(str).str.strip()
    a['Дата']=pd.to_datetime(a['Дата'])
    folds={1:'2024-10-16',2:'2024-10-23',3:'2024-10-30',4:'2024-11-06'}
    hw=np.zeros(len(a),dtype=int)
    for f,s in folds.items():
        m=a['fold']==f; hw[m.values]=((a.loc[m,'Дата']-pd.Timestamp(s)).dt.days//7+1).to_numpy()
    a['horizon_week']=hw
    agg=a.groupby(['Номенклатура','Дата','fold','horizon_week'],dropna=False).agg(
        y_true=('y_true','sum'), y_pred=('y_pred','sum'), y_baseline=('y_baseline','sum')).reset_index()
    agg['cluster']=agg['Номенклатура'].astype(str)+'||'+agg['fold'].astype(str)
    return agg, a

def load_b():
    b=pd.read_parquet('data/models/dafad8731afe/fold_predictions.parquet')
    for c in ['Клиент','Номенклатура','Адрес доставки']: b[c]=b[c].astype(str).str.strip()
    b['Дата']=pd.to_datetime(b['Дата'])
    folds={1:'2024-10-16',2:'2024-10-23',3:'2024-10-30',4:'2024-11-06'}
    hw=np.zeros(len(b),dtype=int)
    for f,s in folds.items():
        m=b['fold']==f; hw[m.values]=((b.loc[m,'Дата']-pd.Timestamp(s)).dt.days//7+1).to_numpy()
    b['horizon_week']=hw
    b['cluster']=b['Номенклатура'].astype(str)+'||'+b['fold'].astype(str)
    return b

def add_baselines(panel, feat_path, train_end_by_fold):
    # panel has Номенклатура,Дата,fold,y_true,cluster
    feat=pd.read_parquet(feat_path)
    feat['Дата']=pd.to_datetime(feat['Дата'])
    feat['Номенклатура']=feat['Номенклатура'].astype(str).str.strip()
    hist=feat[['Номенклатура','Дата','y']].copy()
    hist['y']=pd.to_numeric(hist['y'],errors='coerce').fillna(0.0)
    hist=hist.sort_values(['Номенклатура','Дата'])
    out=panel.copy()
    for fold,train_end in train_end_by_fold.items():
        tr=hist[hist['Дата']<=pd.Timestamp(train_end)]
        mask=out['fold']==fold
        idx=out.index[mask]
        te=out.loc[mask,['Номенклатура','Дата']].copy()
        last=tr.sort_values('Дата').groupby('Номенклатура')['y'].last()
        ma4=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:s.tail(4).mean())
        ma8=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:s.tail(8).mean())
        med4=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:s.tail(4).median())
        # Croston/SBA/TSB
        def croston(series, alpha=0.1, debias=False):
            vals=series.fillna(0.0).to_numpy(); z=vals[vals>0][0] if (vals>0).any() else 0.0; p=1.0; q=1
            for v in vals:
                if v>0: z=z+alpha*(v-z); p=p+alpha*(q-p); q=1
                else: q+=1
            f=z/p if p>0 else 0.0
            if debias: f=f*(1-alpha/2)
            return float(f)
        def tsb(series, alpha=0.1,beta=0.1):
            vals=series.fillna(0.0).to_numpy(); z=vals[vals>0][0] if (vals>0).any() else 0.0; p=0.1 if (vals>0).any() else 0.0
            for v in vals:
                if v>0: z=z+alpha*(v-z); p=p+beta*(1-p)
                else: p=p+beta*(0-p)
            return float(p*z)
        cro=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:croston(s,0.1,False))
        sba=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:croston(s,0.1,True))
        tsbv=tr.sort_values('Дата').groupby('Номенклатура')['y'].apply(lambda s:tsb(s,0.1,0.1))
        lookup52=tr.drop_duplicates(['Номенклатура','Дата']).set_index(['Номенклатура','Дата'])['y']
        out.loc[idx,'pred_naive_last']=te['Номенклатура'].map(last).fillna(0.0).to_numpy()
        out.loc[idx,'pred_ma4']=te['Номенклатура'].map(ma4).fillna(0.0).to_numpy()
        out.loc[idx,'pred_ma8']=te['Номенклатура'].map(ma8).fillna(0.0).to_numpy()
        out.loc[idx,'pred_med4']=te['Номенклатура'].map(med4).fillna(0.0).to_numpy()
        out.loc[idx,'pred_croston']=te['Номенклатура'].map(cro).fillna(0.0).to_numpy()
        out.loc[idx,'pred_sba']=te['Номенклатура'].map(sba).fillna(0.0).to_numpy()
        out.loc[idx,'pred_tsb']=te['Номенклатура'].map(tsbv).fillna(0.0).to_numpy()
        snaive=[]
        for sku,dt in zip(te['Номенклатура'],te['Дата']):
            key=(sku,dt-pd.Timedelta(weeks=52))
            v=lookup52.get(key, np.nan)
            if isinstance(v, pd.Series):
                v=v.iloc[-1] if len(v) else np.nan
            try:
                isna=pd.isna(v)
            except Exception:
                isna=True
            if isna:
                vv=last.get(sku,0.0)
                if isinstance(vv, pd.Series):
                    vv=vv.iloc[-1] if len(vv) else 0.0
                v=vv
            snaive.append(float(v))
        out.loc[idx,'pred_snaive_52']=snaive
    for c in ['pred_naive_last','pred_snaive_52','pred_ma4','pred_ma8','pred_med4','pred_croston','pred_sba','pred_tsb']:
        out[c]=pd.to_numeric(out[c],errors='coerce').fillna(0.0)
    return out

def compute_mase_canonical(panel, feat_path, train_end_by_fold):
    # MASE denominator = in-sample MAE of naive lag-1 forecast by train of same series.
    feat=pd.read_parquet(feat_path)
    feat['Дата']=pd.to_datetime(feat['Дата'])
    feat['Номенклатура']=feat['Номенклатура'].astype(str).str.strip()
    hist=feat[['Номенклатура','Дата','y']].copy()
    hist['y']=pd.to_numeric(hist['y'],errors='coerce').fillna(0.0)
    hist=hist.sort_values(['Номенклатура','Дата'])
    # per series per fold compute scale
    scales={}
    for fold,train_end in train_end_by_fold.items():
        tr=hist[hist['Дата']<=pd.Timestamp(train_end)]
        for sku,grp in tr.groupby('Номенклатура'):
            y=grp['y'].to_numpy()
            if len(y)<2: scales[(sku,fold)]=np.nan; continue
            d=np.mean(np.abs(y[1:]-y[:-1]))
            scales[(sku,fold)]=float(d)
    out=panel.copy()
    out['_scale']=out.apply(lambda r: scales.get((r['Номенклатура'],int(r['fold'])), np.nan), axis=1)
    valid=out[np.isfinite(out['_scale']) & (out['_scale']>0)].copy()
    invalid=out[~(np.isfinite(out['_scale']) & (out['_scale']>0))].copy()
    # MASE per row then aggregate
    def mase_agg(df, pred_col):
        if len(df)==0: return float('nan')
        # unweighted mean of per-row scaled errors
        return float((np.abs(df['y_true']-df[pred_col]) / df['_scale']).mean())
    def mase_weighted(df,pred_col):
        if len(df)==0: return float('nan')
        w=df['y_true'].abs()
        num=((np.abs(df['y_true']-df[pred_col]) / df['_scale']) * w).sum()
        den=w.sum()
        return float(num/den) if den else float('nan')
    return out, valid, invalid, mase_agg, mase_weighted

def metrics_block(df, pred_col, name, baseline_col=None, mase_info=None):
    y=df['y_true'].to_numpy(); yp=df[pred_col].to_numpy()
    res={'name':name,'rows':int(len(df)),'sum_abs_y':float(np.abs(y).sum()),'sum_y_pred':float(yp.sum()),
         'wape':wape(y,yp),'bias':bias(y,yp),'mae':mae(y,yp),'rmse':rmse(y,yp)}
    if baseline_col and baseline_col in df:
        res['relMAE_vs_'+baseline_col]=relmae(y,yp,df[baseline_col].to_numpy())
    if mase_info is not None:
        valid,invalid,mase_agg,mase_w = mase_info
        res['mase_canonical_unweighted']=mase_agg(valid,pred_col)
        res['mase_canonical_weighted_by_abs_y']=mase_w(valid,pred_col)
        res['mase_valid_rows']=int(len(valid))
        res['mase_invalid_rows']=int(len(invalid))
        res['mase_invalid_abs_y_mass']=float(invalid['y_true'].abs().sum())
    return res

def main():
    train_end_by_fold={1:'2024-10-08',2:'2024-10-15',3:'2024-10-22',4:'2024-10-29'}
    agg,a_detail=load_523_agg()
    b=load_b()
    # A metrics on 523-agg panel
    a_metrics=metrics_block(agg,'y_pred','A_posthoc_523agg_sku_week',baseline_col='y_baseline')
    b_metrics=metrics_block(b,'y_pred','B_retrain_sku_week',baseline_col='y_baseline')
    # baselines on A-agg panel (primary comparable to A)
    agg_c=add_baselines(agg,'data/models/523fd779c764/features.parquet',train_end_by_fold)
    b_c=add_baselines(b,'data/models/dafad8731afe/features.parquet',train_end_by_fold)
    # MASE canonical
    agg_mase=compute_mase_canonical(agg_c,'data/models/523fd779c764/features.parquet',train_end_by_fold)
    b_mase=compute_mase_canonical(b_c,'data/models/dafad8731afe/features.parquet',train_end_by_fold)
    def enrich(df,pred,name,mi):
        m=metrics_block(df,pred,name,baseline_col='y_baseline',mase_info=(mi[1],mi[2],mi[3],mi[4]))
        return m
    a_full=enrich(agg_c,'y_pred','A_posthoc_523agg',agg_mase)
    b_full=enrich(b_c,'y_pred','B_retrain_sku_week',b_mase)
    baseline_names=[('pred_naive_last','C_naive_last'),('pred_snaive_52','C_seasonal_naive_52w'),('pred_ma4','C_ma4'),('pred_ma8','C_ma8'),('pred_med4','C_med4'),('pred_croston','C_croston_alpha0.1'),('pred_sba','C_sba_alpha0.1'),('pred_tsb','C_tsb_a0.1_b0.1')]
    c_on_a=[]; c_on_b=[]
    for col,name in baseline_names:
        c_on_a.append(enrich(agg_c,col,name,agg_mase))
        c_on_b.append(enrich(b_c,col,name,b_mase))
    # intersection same y_true rows
    inter=agg[['Номенклатура','Дата','fold','horizon_week','y_true','y_pred','cluster']].merge(
        b[['Номенклатура','Дата','fold','horizon_week','y_true','y_pred']].rename(columns={'y_true':'y_true_b','y_pred':'y_pred_b'}),
        on=['Номенклатура','Дата','fold','horizon_week'],how='inner')
    same=inter[np.abs(inter['y_true']-inter['y_true_b'])<=1e-6].copy()
    same_metrics={'rows':int(len(same)),'sum_abs_y':float(same['y_true'].abs().sum()),'A_wape':wape(same['y_true'],same['y_pred']),'B_wape':wape(same['y_true'],same['y_pred_b']),'delta_B_minus_A':wape(same['y_true'],same['y_pred_b'])-wape(same['y_true'],same['y_pred'])}
    # bootstrap deltas
    # A vs B on same-y rows
    same_bs=same.rename(columns={'y_pred':'y_pred_a','y_pred_b':'y_pred_b'})
    boot_same = cluster_boot_delta(same_bs,'y_pred_b','y_pred_a')
    # B vs MA4 on B panel
    b_c['cluster']=b_c['Номенклатура'].astype(str)+'||'+b_c['fold'].astype(str)
    boot_b_ma4 = cluster_boot_delta(b_c,'y_pred','pred_ma4')
    boot_a_ma4 = cluster_boot_delta(agg_c.assign(cluster=agg_c['Номенклатура'].astype(str)+'||'+agg_c['fold'].astype(str)),'y_pred','pred_ma4')
    # A vs detail 523 (pooling) - need detail-level comparison? pooling on same denominator is A vs 523_agg? No, pooling delta is A_agg_wape - detail_wape.
    # compute detail wape
    detail_wape=wape(a_detail['y_true'],a_detail['y_pred'])
    # bootstrap pooling: sample clusters (sku,fold) from agg and from detail by same cluster membership
    rng=np.random.default_rng(SEED)
    a_detail=a_detail.copy(); a_detail['cluster']=a_detail['Номенклатура'].astype(str)+'||'+a_detail['fold'].astype(str)
    clusters=agg['cluster'].drop_duplicates().to_numpy(); k=len(clusters)
    pool_deltas=[]; pool_a=[]; pool_d=[]
    for _ in range(N_BOOT):
        samp=rng.choice(clusters,size=k,replace=True)
        uniq,cnts=np.unique(samp,return_counts=True); cmap=dict(zip(uniq.tolist(),cnts.tolist()))
        asub=agg[agg['cluster'].isin(cmap)].copy(); asub['w']=asub['cluster'].map(cmap).astype(float)
        dsub=a_detail[a_detail['cluster'].isin(cmap)].copy(); dsub['w']=dsub['cluster'].map(cmap).astype(float)
        den=(asub['y_true'].abs()*asub['w']).sum(); den_d=(dsub['y_true'].abs()*dsub['w']).sum()
        wa=float(((asub['y_pred']-asub['y_true']).abs()*asub['w']).sum()/den)
        wd=float(((dsub['y_pred']-dsub['y_true']).abs()*dsub['w']).sum()/den_d)
        pool_a.append(wa); pool_d.append(wd); pool_deltas.append(wa-wd)
    arr=np.array(pool_deltas)
    boot_pool={'delta':float(wape(agg['y_true'],agg['y_pred'])-detail_wape),'ci95':[float(np.quantile(arr,0.025)),float(np.quantile(arr,0.975))],'wape_A_agg':float(wape(agg['y_true'],agg['y_pred'])),'wape_detail':float(detail_wape),'n_boot':N_BOOT,'seed':SEED,'method':'paired cluster bootstrap over (SKU,fold), weighted resample, percentile 95%','note':'Arithmetic pooling effect only; NOT model improvement.'}

    out={
        'step':'decomposition',
        'gate_cross_level_publish':False,
        'detail_523':{'rows':int(len(a_detail)),'sum_abs_y':float(a_detail['y_true'].abs().sum()),'wape':detail_wape,'bias':bias(a_detail['y_true'],a_detail['y_pred'])},
        'A_agg_523':a_full,
        'B_sku_week':b_full,
        'C_baselines_on_523agg_panel':c_on_a,
        'C_baselines_on_B_panel':c_on_b,
        'same_y_true_intersection':same_metrics,
        'bootstrap':{
            'pooling_Aagg_minus_detail':boot_pool,
            'learning_B_minus_A_on_same_y_rows':boot_same,
            'B_minus_MA4_on_B_panel':boot_b_ma4,
            'A_minus_MA4_on_523agg_panel':boot_a_ma4,
        },
        'notes':['MASE canonical = mean(|y-yhat|/scale) where scale = in-sample MAE of naive lag-1 by train series; zero/invalid scale excluded with mass reported.','relMAE_vs_y_baseline = MAE_model/MAE_y_baseline (renamed; not MASE).','Seasonal naive m=52 weeks, fallback naive_last.','Croston/SBA/TSB fixed alpha=0.1 (working assumption, no train tuning in this script) [ОГРАНИЧЕНИЕ].','No cross-level WAPE comparison published as same-level.']
    }
    Path('reports/h1_sku_weekly').mkdir(parents=True,exist_ok=True)
    Path('reports/h1_sku_weekly/sku_weekly_decomposition.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ok')
    print(json.dumps({'A_wape':a_full['wape'],'B_wape':b_full['wape'],'detail':detail_wape,'same_rows':same_metrics['rows'],'delta_learn':same_metrics['delta_B_minus_A']},ensure_ascii=False))
if __name__=='__main__':
    main()
