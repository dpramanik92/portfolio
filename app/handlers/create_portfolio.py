import pandas as pd
import numpy as np
import yfinance as yf

class current_portfolio:
    def __init__(self,df_stocks):
        self.df_stocks = df_stocks

    def get_stock_data(self,ticker):
        df = pd.DataFrame()
        df['Close'] = yf.download(ticker,period='1Y',progress=False)['Close']
        curr_price = df['Close'][-1]
        ret_day = df['Close'].pct_change()[-1]
        ret_year = df['Close'][-1]/df['Close'][0]-1

        return {'Price':curr_price,'1 day':ret_day,'1 year':ret_year}

    def get_data(self):
        if 'Price' not in self.df_stocks.columns:
            # first time: fetch for all
            self.df_stocks[['Price', '1 day', '1 year']] = self.df_stocks['Ticker'].apply(
                lambda x: pd.Series(self.get_stock_data(x))
            )
        else:
            # only fetch for missing rows
            for idx, row in self.df_stocks[self.df_stocks['Price'].isna()].iterrows():
                data = self.get_stock_data(row['Ticker'])
                for key, val in data.items():
                    self.df_stocks.at[idx, key] = val

        self.df_stocks["Values"] = self.df_stocks['Price']*self.df_stocks['Quantity']
        self.df_stocks['Comp'] = self.df_stocks['Values']/self.df_stocks['Values'].sum()
        self.df_stocks['price day']= self.df_stocks['Values']/(1+self.df_stocks['1 day'])
        self.df_stocks['price year']= self.df_stocks['Values']/(1+self.df_stocks['1 year'])
        self.df_stocks['day chg'] = self.df_stocks['Values'] - self.df_stocks['price day']
        self.df_stocks['year chg'] = self.df_stocks['Values'] - self.df_stocks['price year']
        
        return self.df_stocks


    