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

    def calculate_var(self,alpha=0.01,period=252,back=0):
        port_returns = self.port.data['Total'][-period-back:-1-back].pct_change().dropna()

        
        var = np.percentile(port_returns, alpha*100)*self.port.data['Total'][-1-back]
        bench_var = np.percentile(self.port.bm_data['Val'][-period:].pct_change().dropna(), alpha*100)*self.port.bm_data['Val'][-1]
        return var, bench_var

    # Returns 1 year Var, Total returns (Date,VaR,Return)
    def portfolio_backtest(self):
        df2 = self.port.data.copy().reset_index()
        df2['Return'] = df2['Total'].diff()
        bt = pd.DataFrame(columns=['Date', 'VaR','Return'])

        for i in range(252):
            t = len(df2)-i-1
            var,bench_var = self.calculate_var(back=i)
            ret = df2.loc[t,'Return']
            temp = pd.DataFrame({
                'Date': [df2.loc[t, 'Date']],   # wrap in list
                'VaR': [var],
                'Return':[ret]
            })
            bt = pd.concat([bt, temp], ignore_index=True)
        return bt
                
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
        sharpe = (ann_ret-5)/vol if vol !=0 else np.nan
        bench_sharpe = (bench_ann_ret-5)/bench_vol if bench_vol !=0 else np.nan
        
        # Information Ratio
        ir = (excess_returns.mean()*250)/(excess_returns.std()*np.sqrt(250)) if excess_returns.std() !=0 else np.nan
        
        return {'Volatility (%)': vol, 'Annualized Return (%)': ann_ret, 'Sharpe Ratio': sharpe},{'Volatility (%)': bench_vol, 'Annualized Return (%)': bench_ann_ret, 'Sharpe Ratio': bench_sharpe} 

    def get_drawdowns(self):
        df = self.port.data.copy(deep=True)
        df_peak = ((df['Total'] - np.maximum.accumulate(df['Total']))/df['Total'])*100
        return df_peak

    # Returns the Gini coefficient of the portfolio's asset concentration  
    def gini_coefficient(self):
        current = self.port.data[-1:].drop(columns=['Total'])
        df_perc = current.div(current.sum(axis=1).values, axis=0) * 100
        values = df_perc.values.flatten()
        values = values[values > 0]  # Exclude zero values
        n = len(values)
        if n == 0:
            return np.nan
        sorted_values = np.sort(values)
        cumulative_values = np.cumsum(sorted_values)
        gini = (2 * np.sum((np.arange(1, n + 1) * sorted_values))) / (n * cumulative_values[-1]) - (n + 1) / n
        return gini 


    def plot_analytics(self, height_ratio=(3,2)):
        """
        Plot portfolio analytics with adjustable height ratio for top and bottom panels.
        
        Parameters
        ----------
        height_ratio : tuple
            A tuple like (top_height, bottom_height) controlling relative panel heights.
        """
        fig, ax = plt.subplots(
            2, 2, 
            figsize=(15, 10),
            gridspec_kw={'height_ratios': height_ratio}
        )
        
        fig.suptitle("Portfolio Analytics", size=24, color='navy')

        # Add the composition of the portfolio as a donut chart
        ax[0,0].set_title("Composition", size=20)
        comp = self.get_composition()
        colors = ['#1f77b4', '#aec7e8', '#2ca02c', '#98df8a', '#7f7f7f', '#c7c7c7']  # Shades of blue, grey, and bluish green
        wedges, texts, autotexts = ax[0,0].pie(
            comp.values.flatten(), 
            labels=comp.index, 
            autopct='%1.1f%%', 
            startangle=140, 
            textprops={'fontsize': 9}, 
            colors=colors, 
            wedgeprops={'width': 0.3, 'edgecolor': 'w'}  # Adjusted width for a larger radius
        )
        # Control annotation distance from center
        radius_factor = 1.4  # >1 moves outward, <1 moves inward
        for autotext in autotexts:
            x, y = autotext.get_position()
            autotext.set_position((radius_factor * x, radius_factor * y))
            autotext.set_fontsize(10)
            autotext.set_color("white")
        ax[0,0].set_aspect('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
        plt.setp(autotexts, size=10, weight="bold", color='white')  # Increased annotation size
        total_value = self.port.data['Total'][-1]
        ax[0,0].text(0, 0, f'Total\n{total_value:,.2f}', ha='center', va='center', fontsize=18, weight='bold')      
        
        # Var Back-Test for last 1 year, top-right, daily retuurns time-series with var lines on both sides, color red for breaches, current var as text
        # no spines,
        ax[0,1].set_title("Risk Metrics", size=20)
        bt = self.portfolio_backtest()
        bt['Breach'] = bt['Return'] < bt['VaR']
        ax[0,1].plot(bt['Date'], bt['Return'], color='navy', lw=1.5, label='Daily Return')

        ax[0,1].plot(bt['Date'], bt['VaR'], color='k', lw=1.5, label='VaR (99%)')
        ax[0,1].plot(bt['Date'], -bt['VaR'], color='k', lw=1.5)
        ax[0,1].fill_between(bt['Date'], bt['Return'], bt['VaR'], where=bt['Breach'], color='red', alpha=0.5, label='Breach')
        ax[0,1].axhline(0, color='black', lw=1)
        # ax[0,1].plot(bt2['Date'], bt2['Return'], color='red', alpha=0.5, label='Breach')
        # ax[0,1].plot(
        #         bt.loc[bt['Breach'], 'Date'], 
        #         bt.loc[bt['Breach'], 'Return'], 
        #         color='red', 
        #         linestyle='-',  
        #         label=''
        #     )
        ax[0,1].legend(frameon=False)
        ax[0,1].spines['top'].set_visible(False)
        ax[0,1].spines['right'].set_visible(False)
        ax[0,1].spines['left'].set_visible(False)
        ax[0,1].spines['bottom'].set_visible(False)
        ax[0,1].grid(axis='y', linestyle='--', color='gray', alpha=0.7)
        current_var = bt['VaR'].iloc[0]
        ax[0,1].text(
            0.5, 0.95,  # Coordinates in axes fraction
            f'Current VaR (99%): {current_var:,.2f}',transform=ax[0,1].transAxes)   # Formatted text        

        # compare portfolio cumulative value with benchmark, bottom-left, no spines, navy blue for portfolio and dashed grey curve for benchmark, legend
        # add in text, portfolio annualized return, volatility, sharpe ratio,
        # adn in text benchmark annualized return, volatility, sharpe ratio
        ax[1,0].set_title("Benchmarking", size=20)
        df = self.get_time_series()
        df['Port'] = df['Total']
        df['BM'] = df['Val']
        ax[1,0].plot(df.index, df['Port']/1e5, color='navy', lw=2, label='Portfolio')
        ax[1,0].plot(df.index, df['BM']/1e5, color='grey', lw=2, linestyle='--', label='Benchmark')
        ax[1,0].set_ylabel('Total (INR in lacs)', size=12)  # Updated y-axis label
        ax[1,0].legend(frameon=False)
        ax[1,0].spines['top'].set_visible(False)
        ax[1,0].spines['right'].set_visible(False)
        ax[1,0].spines['left'].set_visible(False)
        ax[1,0].grid(axis='y', linestyle='--', color='gray', alpha=0.7)  # Added y-grid
        
        # Drawdown plot, bottom-right, no spines, red fill, red curves, max drawdown point highlighted, with text
        ax[1,1].set_title("Drawdowns", size=20)
        drawdowns = self.get_drawdowns()
        ax[1,1].fill_between(drawdowns.index, 0, drawdowns, color='red', alpha=0.3)
        ax[1,1].plot(drawdowns.index, drawdowns, color='red', lw=2)
        ax[1,1].axhline(0, color='black', lw=1)
        max_dd = drawdowns.min()
        max_dd_date = drawdowns.idxmin()
        ax[1,1].plot(max_dd_date, max_dd, 'ro')
        ax[1,1].text(max_dd_date, max_dd, f'{max_dd:.2f}%', color='red', fontsize=10, ha='right', va='bottom')
        ax[1,1].set_yticks(np.arange(int(np.min(drawdowns)/5)*5-5, 0, 5))
        ax[1,1].spines['top'].set_visible(False)
        ax[1,1].spines['right'].set_visible(False)
        ax[1,1].spines['left'].set_visible(False)
        ax[1,1].spines['bottom'].set_visible(False)
        ax[1,1].grid(axis='y', linestyle='--', color='gray', alpha=0.7)         

        metrics_port, metrics_bm = self.calculate_risk_metrics()

        # Portfolio Metrics Text
        text = f"Portfolio Metrics:Return: {metrics_port['Annualized Return (%)']:.1f}%; Vol: {metrics_port['Volatility (%)']:.1f}%; Sharpe: {metrics_port['Sharpe Ratio']:.2f}"
        ax[0,0].text(
            -1.5, -1.2,  # Adjusted coordinates for bottom-left placement
            text,
            fontsize=10,
            va='bottom',
            ha='left'
        )

        # Benchmark Metrics Text
        text_bm = f"Benchmark Metrics:Return: {metrics_bm['Annualized Return (%)']:.1f}%; Vol: {metrics_bm['Volatility (%)']:.1f}%; Sharpe: {metrics_bm['Sharpe Ratio']:.2f}"
        ax[0,0].text(
            -1.5, -1.3,  # Adjusted coordinates for bottom-left placement
            text_bm,
            fontsize=10,
            va='bottom',
            ha='left'
        )

        # plt.tight_layout(rect=[0, 0, 1, 0.96])  # leave space for suptitle
        plt.savefig(".//outputs//portfolio_analytics.pdf")
        # plt.show()
