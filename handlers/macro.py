import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import numpy as np        
import yfinance as yf
matplotlib.use('Agg')
class Macros:
    def __init__(self,Indices={'Gold':'GC=F','Comm':'GD=F','Dollar':'DX-Y.NYB','US 10Y':'^TNX','US 3m':'^IRX',
                              'SP500':'^SPX','Nifty50':'^NSEI'},window=1000):
    
        self.tickers = list(Indices.values())
        self.names = list(Indices.keys())

        
        
        self.window = window
        self.data = {}
        for name in self.names:
            df=pd.DataFrame()
            df['Close'] = yf.download(Indices[name],progress=False)['Close']
            self.data[name] = df

    def plot_macros(self,terms=['US 10Y','US 3m']):
        window=self.window
        df_term = self.data[terms[0]]['Close'][-self.window:]-self.data[terms[1]]['Close'][-self.window:]
        fig,ax = plt.subplots(3,2,figsize=(15,10))
        fig.suptitle('Macro Series',size=24,color='navy')
        ax[0,0].plot(df_term[-window:])
        ax[0,1].plot(self.data['US 10Y']['Close'][-window:])
        ax[0,1].plot(self.data['US 3m']['Close'][-window:])
        ax[1,0].plot(self.data['SP500'][-window:]['Close'])
        ax[1,1].plot(self.data['Dollar']['Close'][-window:])
        ax[2,0].plot(self.data['Comm']['Close'][-window:])
        ax[2,1].plot(self.data['Gold']['Close'][-window:])
        ax[0,0].set_xticks([])
        ax[0,1].set_xticks([])
        ax[1,0].set_xticks([])
        ax[1,1].set_xticks([])
        ax[0,0].set_title('10Y-3m Term Spread')
        ax[0,1].set_title('10Y & 3m Terms')
        ax[1,0].set_title('S&P 500')
        ax[1,1].set_title('Dollar Index')
        ax[2,0].set_title('Commodity Index')
        ax[2,1].set_title('Gold')
        plt.savefig(".//outputs//macro_seires.pdf")

    def plot_macro_compare(self):
        
        # Colors for assets
        colors = {'Gold':'gold', 'Comm':'brown', 'SP500':'blue', 'Nifty50':'green', 'Dollar':'purple','US 10Y':'teal','US 3m':'grey'}
        
        # Helper function
        def calc_points(df, period, shift_days=0, volatility=False):
            if volatility:
                vol = df['Close'][-period-shift_days:-shift_days if shift_days!=0 else None].pct_change().dropna().std()*np.sqrt(250)*100
                ret = df['Close'].pct_change(period).shift(shift_days).iloc[-1]*250/period*100
                return vol, ret
            else:
                x = df['Close'].pct_change(period).shift(shift_days).iloc[-1]*100
                y = df['Close'].pct_change(int(period/3)).shift(shift_days).iloc[-1]*100
                return x, y
        
        # Assets
        #dfs = {'Gold': df_gold, 'Com': df_com, 'Sp500': df_sp, 'Nifty': df_nf, 'Dollar': df_dol}
        dfs = self.data
        assets = list(dfs.keys())
        
        # Calculate points
        momentum_current = [calc_points(dfs[a], 60) for a in assets]
        momentum_past = [calc_points(dfs[a], 60, shift_days=10) for a in assets]
        
        risk_current = [calc_points(dfs[a], 60, volatility=True) for a in assets]*100
        risk_past = [calc_points(dfs[a], 60, shift_days=10, volatility=True) for a in assets]
        
        # Plot
        fig, ax = plt.subplots(1,2,figsize=(15,6))
        fig.suptitle('Macro Comparison',size=24,color='navy')
        # --- Momentum ---
        for i, a in enumerate(assets):
            c = colors[a]
            # Past
            ax[0].scatter(momentum_past[i][0]*4, momentum_past[i][1]*12, marker='x', color=c, alpha=0.6, s=80)
            # Current
            ax[0].scatter(momentum_current[i][0]*4, momentum_current[i][1]*12, color=c, s=80)
            ax[0].text(momentum_current[i][0]*4, momentum_current[i][1]*12, a, fontsize=10)
            # Arrow
            ax[0].arrow(momentum_past[i][0]*4, momentum_past[i][1]*12,
                        (momentum_current[i][0]-momentum_past[i][0])*4,
                        (momentum_current[i][1]-momentum_past[i][1])*12,
                        head_width=0.8, head_length=0.8, fc=c, ec=c, linewidth=2)
        
        ax[0].axhline(0)
        ax[0].axvline(0)
        ax[0].set_xlabel('3 month (Annualized) %')
        ax[0].set_ylabel('1 month (Annualized) %')
        ax[0].set_title('Momentum')
        
        # --- Risk-Return (styled like Momentum) ---
        for i, a in enumerate(assets):
            c = colors[a]
            # Past
            ax[1].scatter(risk_past[i][0], risk_past[i][1], marker='x', color=c, alpha=0.6, s=80)
            # Current
            ax[1].scatter(risk_current[i][0], risk_current[i][1], color=c, s=80)
            ax[1].text(risk_current[i][0], risk_current[i][1], a, fontsize=10)
            # Arrow
            ax[1].arrow(risk_past[i][0], risk_past[i][1],
                        risk_current[i][0]-risk_past[i][0],
                        risk_current[i][1]-risk_past[i][1],
                        head_width=0.8, head_length=0.8, fc=c, ec=c, linewidth=2)
        
        # Optional: make axes more balanced and readable
        ax[1].set_xlabel('3m Annualized Vol %')
        ax[1].set_ylabel('3m Annualized Ret%')
        ax[1].set_title('Risk-Return')
        ax[1].axhline(0)
        ax[1].axvline(0)
        
        plt.tight_layout()
        plt.savefig(".//outputs//macro_compare.pdf")
    
            
            
    
        
