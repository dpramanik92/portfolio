import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

class Analytics:
    def __init__(self,port):
        self.port  = port

    def get_time_series(self):
        bm = self.port.bm_data['Val']
        val = self.port.data['Total']

        df = pd.concat([bm,val],axis=1).ffill().dropna()
        return df

    def get_composition(self):
        current = self.port.data[-1:].drop(columns=['Total'])
        df_perc = current.div(current.sum(axis=1).values, axis=0) * 100

        # Transpose
        result = df_perc.T
        return result

    def calculate_var(self,alpha=0.01,period=252):
        port_returns = self.port.data['Total'][-period:].pct_change().dropna()
        var = np.percentile(port_returns, alpha*100)*self.port.data['Total'][-1]
        bench_var = np.percentile(self.port.bm_data['Val'][-period:].pct_change().dropna(), alpha*100)*self.port.bm_data['Val'][-1]
        return var, bench_var
    
    def calculate_risk_metrics(self):
        port_returns = self.port.data['Total'].pct_change().dropna()
        bench_returns = self.port.bm_data['Val'].pct_change().dropna()
        excess_returns = port_returns - bench_returns.reindex(port_returns.index).ffill().bfill()
        
        # Annualized Volatility
        vol = port_returns.std()*np.sqrt(250)*100
        bench_vol = bench_returns.std()*np.sqrt(250)*100
        
        # Annualized Return
        ann_ret = port_returns.mean()*250*100
        bench_ann_ret = bench_returns.mean()*250*100
        
        # Sharpe Ratio (Assuming risk-free rate is 0)
        sharpe = ann_ret/vol if vol !=0 else np.nan
        bench_sharpe = bench_ann_ret/bench_vol if bench_vol !=0 else np.nan
        
        # Information Ratio
        ir = (excess_returns.mean()*250)/(excess_returns.std()*np.sqrt(250)) if excess_returns.std() !=0 else np.nan
        
        return {'Volatility (%)': vol, 'Annualized Return (%)': ann_ret, 'Sharpe Ratio': sharpe
                , 'Information Ratio': ir}, {'Volatility (%)': bench_vol, 'Annualized Return (%)': bench_ann_ret, 'Sharpe Ratio': bench_sharpe} 

    