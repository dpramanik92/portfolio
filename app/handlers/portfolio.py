import pandas as pd
import numpy as np
import yfinance as yf

class Portfolio:
    def __init__(self,window=1250,benchmark='^NSEI'):
        self.window = window
        self.bm = benchmark

    def __get_proxy(self,col):
        
        temp = pd.concat([self.data[col],self.bm_data['D']],axis=1)
        temp['D'] = temp['D'].fillna(0)
        beta,resid = self.__get_corr(col)
        temp = temp.reset_index()
        for i in reversed(temp.index):
            if pd.isna(temp.loc[i,col]):
                noise = np.random.normal(0, resid)  
                temp.loc[i,col] = temp.loc[i+1,col]/(1+beta*temp.loc[i,'D']+noise)
        return temp
    
    def __get_corr(self,col):
        s1 = self.data[col].pct_change()
        s2 = self.bm_data['D']
        S = pd.concat([s1,s2],axis=1)
        aligned = S.dropna()
        cov = aligned.cov().iloc[0, 1]
        var = s2.var()
    
        # Residual volatility
        residuals = S[s1.name] - cov/var * S['D']
        resid_std = residuals.std()
    
        
        return cov/var,resid_std  
    def load_portfolio_session(self,portfolio):
        self.portfolio = portfolio    
    def load_portfolio_file(self,filename):
        self.portfolio = pd.read_csv(filename)
    
    def load_data(self):
        self.load_benchmark(self.bm)
        self.bm_data = self.bm_data[-self.window:]
        
        self.data = pd.DataFrame()
        for i,ticker in enumerate(self.portfolio['Ticker']):
            name = self.portfolio.loc[i,'Name']
            quant = self.portfolio.loc[i,'Quantity']
            df = pd.DataFrame()
            df[name] = yf.download(ticker,progress=False)['Close']*quant
            # print(df)
            df = df.reset_index()
            if self.data.empty:
                self.data = df
            else:
                
                self.data = pd.merge(self.data, df,on='Date',how='outer')
        self.data=self.data[-self.window:]

        df2 = self.data.copy()
        self.data.set_index('Date',drop=True,inplace=True)
        self.data = self.data.ffill()
        
        npcols = self.data.columns[self.data.isna().any()]

        for col in npcols:
            temp = self.__get_proxy(col)
            df2 = df2.merge(temp[['Date',col]],on='Date',how='outer')
            df2 = df2.drop(columns=[f"{col}_x"])
            df2 = df2.rename(columns={f"{col}_y": col})
        df2.set_index('Date',drop=True,inplace=True)
        df2 = df2.ffill()
        self.data = df2.copy().dropna()
        self.data['Total'] = self.data.sum(axis=1)

        initial_value = self.data['Total'][0]
        self.bm_data['Val'] = self.bm_data['Close']/self.bm_data['Close'][0]*initial_value
        

    def load_benchmark(self,bm):
        self.bm = bm
        self.bm_data = pd.DataFrame()
        self.bm_data['Close'] = yf.download(bm,progress=False)['Close']
        self.bm_data['D'] = self.bm_data['Close'].pct_change()

