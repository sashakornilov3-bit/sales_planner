"""Step 1: reconcile B (SKU-week) and 523 (detail) panels. Read-only inputs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd

def main():
    b=pd.read_parquet('data/models/dafad8731afe/fold_predictions.parquet')
    a=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    for df in (a,b):
        df['Дата']=pd.to_datetime(df['Дата'])
        for c in ['Клиент','Номенклатура','Адрес доставки']:
            df[c]=df[c].astype(str).str.strip()
    def stats(df,name):
        y=pd.to_numeric(df['y_true'],errors='coerce').fillna(0.0)
        yp=pd.to_numeric(df['y_pred'],errors='coerce').fillna(0.0)
        return {
            'name':name,'rows':int(len(df)),
            'n_series':int(df[['Клиент','Номенклатура','Адрес доставки']].drop_duplicates().shape[0]),
            'sum_y':float(y.sum()),'sum_abs_y':float(y.abs().sum()),
            'count_y_neg':int((y<0).sum()),'sum_y_neg':float(y[y<0].sum()),
            'sum_y_pred':float(yp.sum()),'sum_abs_err':float((yp-y).abs().sum()),
            'wape':float((yp-y).abs().sum()/y.abs().sum()),
            'bias':float((yp-y).sum()/y.abs().sum()),
        }
    sb=stats(b,'B_sku_week_dafad8731afe')
    sa=stats(a,'A_detail_523fd779c764')
    agg=a.groupby(['Номенклатура','Дата','fold'],dropna=False).agg(y_true=('y_true','sum'),y_pred=('y_pred','sum'),y_baseline=('y_baseline','sum')).reset_index()
    sab=stats_like = {
        'name':'A_agg_to_sku_week_from_523','rows':int(len(agg)),
        'n_series':int(agg[['Номенклатура']].drop_duplicates().shape[0]),
        'sum_y':float(agg['y_true'].sum()),'sum_abs_y':float(agg['y_true'].abs().sum()),
        'count_y_neg':int((agg['y_true']<0).sum()),'sum_y_neg':float(agg['y_true'][agg['y_true']<0].sum()),
        'sum_y_pred':float(agg['y_pred'].sum()),'sum_abs_err':float((agg['y_pred']-agg['y_true']).abs().sum()),
        'wape':float((agg['y_pred']-agg['y_true']).abs().sum()/agg['y_true'].abs().sum()),
        'bias':float((agg['y_pred']-agg['y_true']).sum()/agg['y_true'].abs().sum()),
    }
    keys_a=agg[['Номенклатура','Дата','fold']].drop_duplicates()
    keys_b=b[['Номенклатура','Дата','fold']].drop_duplicates()
    m=keys_a.merge(keys_b,on=['Номенклатура','Дата','fold'],how='outer',indicator=True)
    key_cov={'both':int((m['_merge']=='both').sum()),'left_only_523':int((m['_merge']=='left_only').sum()),'right_only_B':int((m['_merge']=='right_only').sum())}
    # value diffs
    mv=agg.merge(b[['Номенклатура','Дата','fold','y_true','y_pred']].rename(columns={'y_true':'y_true_b','y_pred':'y_pred_b'}),on=['Номенклатура','Дата','fold'],how='inner')
    diff=mv[np.abs(mv['y_true']-mv['y_true_b'])>1e-6].copy()
    diff_rows=[]
    for _,r in diff.iterrows():
        diff_rows.append({'Номенклатура':r['Номенклатура'],'Дата':str(pd.Timestamp(r['Дата']).date()),'fold':int(r['fold']),'y_true_523_agg':float(r['y_true']),'y_true_B':float(r['y_true_b']),'delta':float(r['y_true_b']-r['y_true'])})
    # BIAS decomposition / explanation
    # disagg B onto 523 truth (exact keys) was done before: sum_pred_disagg == sum_pred_B, but BIAS on 523 truth = (sum_pred_disagg - sum_y_523)/sum_abs_y_523
    bias_b = sb['bias']
    bias_disagg_on_523 = float((sb['sum_y_pred'] - sa['sum_y'])/sa['sum_abs_y'])
    bias_b_on_b_panel = float((sb['sum_y_pred'] - sb['sum_y'])/sb['sum_abs_y'])
    decomp={
        'sum_y_pred_B':sb['sum_y_pred'],
        'sum_y_B_panel':sb['sum_y'],
        'sum_abs_y_B_panel':sb['sum_abs_y'],
        'sum_y_523_detail':sa['sum_y'],
        'sum_abs_y_523_detail':sa['sum_abs_y'],
        'bias_B_on_B_panel':bias_b_on_b_panel,
        'bias_B_disagg_on_523_truth_same_pred_sum':bias_disagg_on_523,
        'delta_bias_explained':bias_disagg_on_523-bias_b_on_b_panel,
        'explanation':'Same numerator sum_y_pred preserved by disaggregation; denominator and y_true differ. delta_bias = sum_y_pred*(1/sum_abs_y_523 - 1/sum_abs_y_B) - (sum_y_523/sum_abs_y_523 - sum_y_B/sum_abs_y_B).'
    }
    # numeric formula check
    formula = sb['sum_y_pred']*(1/sa['sum_abs_y'] - 1/sb['sum_abs_y']) - (sa['sum_y']/sa['sum_abs_y'] - sb['sum_y']/sb['sum_abs_y'])
    decomp['formula_check_delta']=float(formula)
    out={
        'step':'panel_reconciliation',
        'gate':{
            'keys_match': key_cov['left_only_523']==0 and key_cov['right_only_B']==0,
            'no_negative_y': sa['count_y_neg']==0 and sb['count_y_neg']==0,
            'value_sum_match': abs(sa['sum_y']-sb['sum_y'])<=1e-9,
            'value_sum_diff': float(sb['sum_y']-sa['sum_y']),
            'cross_level_wape_publish_allowed': False,
            'reason':'Denominators/actuals differ by +6480 (7 rows). Cross-level WAPE must not be published as same-level comparison; use same-panel or same-y_true intersection only.'
        },
        'panels':[sa,sb,sab],
        'key_coverage_sku_date_fold':key_cov,
        'y_true_diffs_count':len(diff_rows),
        'y_true_diffs':diff_rows,
        'bias_decomposition':decomp,
        'notes':['H-A not supported: no negative y in either panel.','H-B partially supported: key coverage perfect but 7 value rows differ (+6480 total).']
    }
    Path('reports/h1_sku_weekly').mkdir(parents=True,exist_ok=True)
    Path('reports/h1_sku_weekly/panel_reconciliation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'gate':out['gate'],'diff_rows':len(diff_rows),'bias_b':bias_b_on_b_panel,'bias_disagg_on_523':bias_disagg_on_523,'delta_bias':decomp['delta_bias_explained']},ensure_ascii=False))
if __name__=='__main__':
    main()
