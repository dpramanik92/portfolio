import matplotlib
# matplotlib.use('Agg')  # set backend before importing pyplot
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import yfinance as yf


class Macros:
    def __init__(self, Indices=None, window=1000,local=0,data=None):
        if Indices is None:
            Indices = {
                'Gold': 'GC=F',
                'Comm': 'GD=F',
                'Dollar': 'DX-Y.NYB',
                'US 10Y': '^TNX',
                'US 3m': '^IRX',
                'SP500': '^SPX',
                'Nifty50': '^NSEI',
            }
        self.indices = Indices
        self.tickers = list(Indices.values())
        self.names = list(Indices.keys())
        self.window = window
        self.data: dict[str, pd.DataFrame] = {}
        self.fetch_data()

    # ----------------------------
    # Data loading
    # ----------------------------
    def fetch_data(self,local=1,df=None):
        
        self.data = {}
        for name, ticker in self.indices.items():
            if local != 0:
                df = pd.DataFrame()
                df = yf.download(ticker, progress=True)
                if df is None or df.empty:
                    self.data[name] = pd.DataFrame(columns=['Close'])
                    continue
                self.data[name] = df[['Close']].dropna()
            else:
                self.data[name] = df

    # ----------------------------
    # Helpers: calculations only
    # ----------------------------
    def get_close_series(self, name: str) -> pd.Series:
        print(name)
        df = self.data.get(name, pd.DataFrame(columns=['Close']))
        return df['Close'].dropna()

    def window_series(self, s: pd.Series, window: int | None = None) -> pd.Series:
        if s is None or s.empty:
            return pd.Series(dtype=float)
        w = self.window if window is None else window
        return s.iloc[-w:]

    def compute_term_spread(self, terms=('US 10Y', 'US 3m'), window: int | None = None) -> pd.Series:
        s1 = self.get_close_series(terms[0])
        s2 = self.get_close_series(terms[1])
        print(s2)
        # Align indices before subtraction
        aligned = pd.concat([s1.rename(columns={'^TNX':terms[0]}), s2.rename(columns={'^IRX':terms[1]})], axis=1).dropna()
        print(aligned)
        spread = aligned[terms[0]] - aligned[terms[1]]
        return self.window_series(spread, window)

    def compute_momentum_xy(self, series: pd.Series, period: int, shift_days: int = 0) -> tuple[float, float]:
        """
        x: period return (%)
        y: (period/3) return (%)
        """
        if series is None or series.empty or len(series) <= period + shift_days + 1:
            return np.nan, np.nan
        x = series.pct_change(period).shift(shift_days).iloc[-1] * 100.0
        y = series.pct_change(max(1, int(period / 3))).shift(shift_days).iloc[-1] * 100.0
        return float(x), float(y)

    def compute_risk_return(self, series: pd.Series, period: int, shift_days: int = 0) -> tuple[float, float]:
        """
        vol: annualized volatility over last 'period' days (%)
        ret: annualized return over 'period' with shift (%)
        """
        if series is None or series.empty or len(series) <= period + shift_days + 1:
            return np.nan, np.nan
        # Vol over trailing 'period' window (no shift)
        window_slice = series.iloc[-(period + shift_days): -shift_days or None]
        vol = window_slice.pct_change().dropna().std() * np.sqrt(250) * 100.0
        # Annualized return using period horizon with shift
        ret = series.pct_change(period).shift(shift_days).iloc[-1] * (250 / period) * 100.0
        return float(vol), float(ret)

    # ----------------------------
    # Prepare data (no plotting)
    # ----------------------------
    def prepare_macros_data(self, terms=('US 10Y', 'US 3m'), window: int | None = None) -> dict:
        w = self.window if window is None else window
        data = {
            'term_spread': self.compute_term_spread(terms=terms, window=w),
            'US 10Y': self.window_series(self.get_close_series('US 10Y'), w),
            'US 3m': self.window_series(self.get_close_series('US 3m'), w),
            'SP500': self.window_series(self.get_close_series('SP500'), w),
            'Dollar': self.window_series(self.get_close_series('Dollar'), w),
            'Comm': self.window_series(self.get_close_series('Comm'), w),
            'Gold': self.window_series(self.get_close_series('Gold'), w),
        }
        return data

    def prepare_macro_compare_data(
        self,
        period: int = 60,
        shift_days_past: int = 10,
        momentum_scale: tuple[float, float] = (4.0, 12.0),
    ) -> dict:
        """
        Returns dict with momentum and risk-return points for each asset:
        {
          'assets': [...],
          'colors': {...},
          'momentum_current': {asset: (x, y)},  # scaled
          'momentum_past': {asset: (x, y)},     # scaled
          'risk_current': {asset: (vol, ret)},
          'risk_past': {asset: (vol, ret)},
        }
        """
        colors = {
            'Gold': 'gold',
            'Comm': 'brown',
            'SP500': 'blue',
            'Nifty50': 'green',
            'Dollar': 'purple',
            'US 10Y': 'teal',
            'US 3m': 'grey',
        }
        assets = list(self.data.keys())
        mom_curr, mom_past = {}, {}
        risk_curr, risk_past = {}, {}

        for a in assets:
            s = self.get_close_series(a)
            # Momentum (unscaled)
            mx, my = self.compute_momentum_xy(s, period=period, shift_days=0)
            px, py = self.compute_momentum_xy(s, period=period, shift_days=shift_days_past)
            # Apply display scaling here (so plots are dumb)
            sx, sy = momentum_scale
            mom_curr[a] = (mx * sx if pd.notna(mx) else np.nan, my * sy if pd.notna(my) else np.nan)
            mom_past[a] = (px * sx if pd.notna(px) else np.nan, py * sy if pd.notna(py) else np.nan)

            # Risk-return
            v1, r1 = self.compute_risk_return(s, period=period, shift_days=0)
            v2, r2 = self.compute_risk_return(s, period=period, shift_days=shift_days_past)
            risk_curr[a] = (v1, r1)
            risk_past[a] = (v2, r2)

        return {
            'assets': assets,
            'colors': colors,
            'momentum_current': mom_curr,
            'momentum_past': mom_past,
            'risk_current': risk_curr,
            'risk_past': risk_past,
            'period': period,
            'shift_days_past': shift_days_past,
            'momentum_scale': momentum_scale,
        }

    # ----------------------------
    # Plotting only (no calculations)
    # ----------------------------
    def plot_macros(self, prepared: dict, out_path: str = "./outputs/macro_series.pdf"):
        term_spread = prepared['term_spread']
        us10y = prepared['US 10Y']
        us3m = prepared['US 3m']
        sp500 = prepared['SP500']
        dollar = prepared['Dollar']
        comm = prepared['Comm']
        gold = prepared['Gold']

        fig, ax = plt.subplots(3, 2, figsize=(15, 10))
        fig.suptitle('Macro Series', size=24, color='navy')

        ax[0, 0].plot(term_spread.index, term_spread.values)
        ax[0, 1].plot(us10y.index, us10y.values, label='US 10Y')
        ax[0, 1].plot(us3m.index, us3m.values, label='US 3m')
        ax[0, 1].legend(loc='upper left')

        ax[1, 0].plot(sp500.index, sp500.values)
        ax[1, 1].plot(dollar.index, dollar.values)
        ax[2, 0].plot(comm.index, comm.values)
        ax[2, 1].plot(gold.index, gold.values)

        # formatting
        for r in range(3):
            for c in range(2):
                ax[r, c].set_xticks([])

        ax[0, 0].set_title('10Y-3m Term Spread')
        ax[0, 1].set_title('10Y & 3m Terms')
        ax[1, 0].set_title('S&P 500')
        ax[1, 1].set_title('Dollar Index')
        ax[2, 0].set_title('Commodity Index')
        ax[2, 1].set_title('Gold')

        plt.tight_layout()
        # plt.show()
        plt.savefig(out_path)
        plt.close(fig)

    def plot_macro_compare(self, prepared: dict, out_path: str = "./outputs/macro_compare.pdf"):
        assets = prepared['assets']
        colors = prepared['colors']
        mom_curr = prepared['momentum_current']
        mom_past = prepared['momentum_past']
        risk_curr = prepared['risk_current']
        risk_past = prepared['risk_past']

        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Macro Comparison', size=24, color='navy')

        # Momentum panel
        for a in assets:
            c = colors.get(a, 'black')
            px, py = mom_past.get(a, (np.nan, np.nan))
            cx, cy = mom_curr.get(a, (np.nan, np.nan))
            if not (pd.isna(px) or pd.isna(py)):
                ax[0].scatter(px, py, marker='x', color=c, alpha=0.6, s=80)
            if not (pd.isna(cx) or pd.isna(cy)):
                ax[0].scatter(cx, cy, color=c, s=80)
                ax[0].text(cx, cy, a, fontsize=10)
            # arrow from past to current if both valid
            if not (pd.isna(px) or pd.isna(py) or pd.isna(cx) or pd.isna(cy)):
                ax[0].arrow(px, py, cx - px, cy - py, head_width=0.8, head_length=0.8, fc=c, ec=c, linewidth=2)

        ax[0].axhline(0, color='black', linewidth=1)
        ax[0].axvline(0, color='black', linewidth=1)
        ax[0].set_xlabel('3 month (Annualized) % (scaled)')
        ax[0].set_ylabel('1 month (Annualized) % (scaled)')
        ax[0].set_title('Momentum')

        # Risk-return panel
        for a in assets:
            c = colors.get(a, 'black')
            pv, pr = risk_past.get(a, (np.nan, np.nan))
            cv, cr = risk_curr.get(a, (np.nan, np.nan))
            if not (pd.isna(pv) or pd.isna(pr)):
                ax[1].scatter(pv, pr, marker='x', color=c, alpha=0.6, s=80)
            if not (pd.isna(cv) or pd.isna(cr)):
                ax[1].scatter(cv, cr, color=c, s=80)
                ax[1].text(cv, cr, a, fontsize=10)
            if not (pd.isna(pv) or pd.isna(pr) or pd.isna(cv) or pd.isna(cr)):
                ax[1].arrow(pv, pr, cv - pv, cr - pr, head_width=0.8, head_length=0.8, fc=c, ec=c, linewidth=2)

        ax[1].set_xlabel('3m Annualized Vol %')
        ax[1].set_ylabel('3m Annualized Ret %')
        ax[1].set_title('Risk-Return')
        ax[1].axhline(0, color='black', linewidth=1)
        ax[1].axvline(0, color='black', linewidth=1)

        plt.tight_layout()
        plt.savefig(out_path)
        # plt.show()
        plt.close(fig)





