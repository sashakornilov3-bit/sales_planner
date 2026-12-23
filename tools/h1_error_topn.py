import json
from pathlib import Path
import numpy as np, pandas as pd

def main():
    b=pd.read_parquet('data/models/dafad8731afe/fold_predictions.parquet')
    a=pd.read_parquet('data/models/523fd779c764/fold_predictions.parquet')
    for df in (a,b):
        for c in ['Клиент','Номенклатура','Адрес доставки']:
            df[c]=df[c].astype(str).str.strip()
        df['Дата']=pd.to_datetime(df['Дата'])
    # aggregate A
    agg=a.groupby(['Номенклатура','Дата','fold'],dropna=False).agg(y_true=('y_true','sum'),y_pred=('y_pred','sum')).reset_index()
    # top 50 by abs error for B and A
    def topn(df, pred_col, name):
        d=df.copy()
        d['abs_err']=np.abs(pd.to_numeric(d[pred_col])-pd.to_numeric(d['y_true']))
        d['err']=pd.to_numeric(d[pred_col])-pd.to_numeric(d['y_true'])
        total_abs_err=float(np.abs(pd.to_numeric(df[pred_col])-pd.to_numeric(df['y_true'])).sum())
        total_abs_y=float(pd.to_numeric(df['y_true']).abs().sum())
        t=d.nlargest(50,'abs_err').copy()
        rows=[]
        for _,r in t.iterrows():
            rows.append({'Номенклатура':r['Номенклатура'],'Дата':str(pd.Timestamp(r['Дата']).date()),'fold':int(r['fold']),'y_true':float(r['y_true']),'y_pred':float(r[pred_col]),'abs_err':float(r['abs_err']),'err':float(r['err'])})
        top_sum=float(t['abs_err'].sum())
        return {
            'name':name,'total_abs_err':total_abs_err,'total_abs_y':total_abs_y,'wape':total_abs_err/total_abs_y,
            'top50_abs_err_sum':top_sum,'top50_share_of_abs_err':top_sum/total_abs_err if total_abs_err else None,
            'top50_share_of_abs_y':top_sum/total_abs_y if total_abs_y else None,
            'rows':rows
        }
    res={'A_agg_sku_week':topn(agg,'y_pred','A_agg_523_sku_week'), 'B_sku_week':topn(b,'y_pred','B_dafad8731afe_sku_week')}
    # tail diagnostics
    for key,df,pred_col in [('A_agg_sku_week',agg,'y_pred'),('B_sku_week',b,'y_pred')]:
        d=df.copy(); d['abs_err']=np.abs(pd.to_numeric(d[pred_col])-pd.to_numeric(d['y_true']))
        by_sku=d.groupby('Номенклатура')['abs_err'].sum().sort_values(ascending=False).head(10)
        res[key]['top10_sku_by_abs_err']=[{'Номенклатура':k,'abs_err_sum':float(v),'share_of_abs_err':float(v/d['abs_err'].sum())} for k,v in by_sku.items()]
        # RMSE/MAE
        rmse=float(np.sqrt(np.mean((pd.to_numeric(d[pred_col])-pd.to_numeric(d['y_true']))**2)))
        mae=float(np.mean(np.abs(pd.to_numeric(d[pred_col])-pd.to_numeric(d['y_true']))))
        res[key]['rmse']=rmse; res[key]['mae']=mae; res[key]['rmse_over_mae']=rmse/mae if mae else None
    Path('reports/h1_sku_weekly/error_topn.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ok')
if __name__=='__main__':
    main()
