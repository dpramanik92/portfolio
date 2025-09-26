import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import numpy as np        
import yfinance as yf

class BenchMark:    
    def __init__(self,window=500,bm='^NSEI'):


        self.window = window
        self.bm = bm
        self.data = pd.DataFrame()
        self.data['Close'] = yf.download(bm,progress=False)['Close']

    def __map_period(self,period):
        period_dict = {'d':1,'m':20,'M':20,'w':5,'Q':60,'Y':250}
        if len(period)>1:
            days = int(period[0])*period_dict[period[1]]
        else:
            days = period_dict[period[0]]
        return days        

    def get_drawdowns(self,window=None):
        _window = self.window
        if window !=None:
            _window = window
        df = self.data.copy(deep=True)
        df_peak = ((df['Close'] - np.maximum.accumulate(df['Close']))/df['Close'])[-_window:]*100
        return df_peak
        
    def compute_metrics(self,momentum=['3M','1M']):
        df = self.data.copy(deep=True)
        long = self.__map_period(momentum[0])
        short = self.__map_period(momentum[1])
        
        df[momentum[0]] = df['Close'].pct_change(long)*250/long
        df[momentum[1]] = df['Close'].pct_change(short)*250/short
        df['ret'] = df['Close'].pct_change(250)
        df['D'] = df['Close'].pct_change()
        self.ma_long = 'Ma ' + str(long)
        self.ma_short = 'Ma ' + str(short)
        df[self.ma_long] = df['Close'].rolling(long).mean()
        df[self.ma_short] = df['Close'].rolling(short).mean()
        df['drawdowns'] = self.get_drawdowns()
        

        return df

    def plot_metrics(self,momentum=['3M','1M'],window=None):
        if window!=None:
            self.window=window
        df = self.compute_metrics(momentum=momentum)
        fig,ax = plt.subplots(4,1,figsize=(15,12))
        fig.suptitle('Benchmark Metrics',size=24,color='navy')
        ax[0].plot(df['Close'][-self.window:],label='BM',c='b')
        ax[0].plot(df[self.ma_long][-self.window:],label='MA '+momentum[0],c='r')
        ax[0].plot(df[self.ma_short][-self.window:],label='MA '+momentum[1],c='g')
        
        ax[1].plot(df[momentum[0]][-self.window:]*100,c='r',label=momentum[0])
        ax[1].plot(df[momentum[1]][-self.window:]*100,c='g',label=momentum[1])
        ax[1].axhline(0)
        ax[0].set_xticks([])
        ax[1].set_xticks([])
        ax[2].set_xticks([])
        
        # ax[1].set_ylim(0,20)
        # ax[1].plot(nifty['3w'][-250:],c='g',label='3W')
        df2 = df.copy()
        df2 = df[-self.window:]
        ax[2].plot(df2['ret'],c='b',label='Ret')
        ax[2].axhline(df2['ret'].mean(),c='k')
        ax[2].fill_between(df2.index,np.std(df2['ret']),-np.std(df2['ret']),color='grey',alpha=0.3)
        
        ax[3].fill_between(df.index,0,df['drawdowns'],color='r',alpha=0.4,lw=2)
        ax[3].axhline(0)
        ax[3].set_yticks(np.arange(int(np.min(df['drawdowns'])/5)*5-5,0,5))
        
        
        ax[1].legend(frameon=False)
        ax[0].legend(frameon=False)
        ax[3].grid(axis='y', linestyle='--', color='gray', alpha=0.7)
        plt.savefig(".//outputs//benchmark_metrics.pdf")

