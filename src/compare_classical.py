"""Extra check: SARIMA and Holt-Winters on the same 52-week backtest. Run after run_all.py:  python src/compare_classical.py"""
import sys, warnings, time; import os; os.chdir(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0,'src'); warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
d=pd.read_csv('outputs/daily_clean.csv',parse_dates=['Date'],index_col='Date'); y=d.Total.astype(float).asfreq('D')
bt=pd.read_csv('outputs/backtest_daily.csv',parse_dates=['origin','date'])
origins=sorted(bt.origin.unique())
rows=[]; t=time.time()
for o in origins:
    o=pd.Timestamp(o); hist=np.log1p(y[:o]); idx=pd.date_range(o+pd.Timedelta(days=1),periods=7)
    hw=ExponentialSmoothing(hist,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7).fit()
    p_hw=np.expm1(hw.forecast(7).values)
    sa=SARIMAX(hist[-730:],order=(1,0,1),seasonal_order=(1,1,1,7)).fit(disp=False)
    p_sa=np.expm1(sa.forecast(7).values)
    for name,p in [('Holt-Winters (ETS)',p_hw),('SARIMA(1,0,1)(1,1,1,7)',p_sa)]:
        for dt,v in zip(idx,p): rows.append((o,dt,name,v,y[dt]))
alt=pd.DataFrame(rows,columns=['origin','date','model','pred','actual'])
allbt=pd.concat([bt[['origin','date','model','pred','actual']],alt])
s=allbt.groupby('model').apply(lambda g: pd.Series({'MAE':(g.pred-g.actual).abs().mean(),'MAPE_%':100*((g.pred-g.actual).abs()/g.actual).mean()}))
s['vs naive']=s.MAE/s.loc['Seasonal naive (t-7)','MAE']
print(s.sort_values('MAE').round(3)); print('secs',round(time.time()-t))
o=pd.Timestamp('2026-11-30'); hist=np.log1p(y)
print('HW Dec',np.round(np.expm1(ExponentialSmoothing(hist,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7).fit().forecast(7).values)))
print('SARIMA Dec',np.round(np.expm1(SARIMAX(hist[-730:],order=(1,0,1),seasonal_order=(1,1,1,7)).fit(disp=False).forecast(7).values)))
