from flask import Blueprint, render_template, request, redirect, url_for, flash, session
import pandas as pd
from datetime import datetime
import csv
import io
from flask import send_file, make_response
import tempfile
import os
import numpy as np
routes = Blueprint('routes', __name__)

# Helper (place near top or utilities)
def _df_from_uploaded_file(file_storage):
    filename = file_storage.filename.lower()
    data = file_storage.read()
    if filename.endswith('.csv'):
        return pd.read_csv(io.BytesIO(data))
    if filename.endswith('.json'):
        return pd.read_json(io.BytesIO(data))
    raise ValueError("Unsupported file type (use .csv or .json)")

def get_portfolio():
    """Load portfolio from session or create empty DataFrame"""
    if 'portfolio' in session:
        # Convert session data back to DataFrame
        portfolio_data = session['portfolio']
        if portfolio_data:
            df_stocks = pd.DataFrame(portfolio_data)
            from app.handlers.create_portfolio import current_portfolio
            curr = current_portfolio(df_stocks)
            enriched_df = curr.get_data()
            return enriched_df
        else:
            return pd.DataFrame(columns=['Ticker', 'Quantity', 'Date_Added'])
    else:
        # Create empty portfolio DataFrame
        return pd.DataFrame(columns=['Ticker', 'Quantity', 'Date_Added'])

def save_portfolio(df):
    """Save portfolio DataFrame to session (only basic columns)"""
    # Only save basic columns to session, market data will be fetched fresh each time
    basic_columns = ['Ticker', 'Quantity', 'Date_Added', 'Name']
    
    # Check which columns are available and create basic dataframe
    available_columns = [col for col in basic_columns if col in df.columns]
    basic_df = df[available_columns]
    
    session['portfolio'] = basic_df.to_dict('records')
    session.permanent = True

@routes.route('/')
def home():
    # Load current portfolio to display
    portfolio_df = get_portfolio()
    if 'portfolio_json' in session:
        try:
            sess_df = pd.read_json(session['portfolio_json'])
            # If you already construct 'portfolio' elsewhere, only overwrite when empty / None
            if portfolio_df is None or portfolio_df.empty:
                portfolio_df = sess_df
        except Exception:
            pass
    return render_template('index.html', portfolio=portfolio_df)

@routes.route('/add_stock', methods=['POST'])
def add_stock():
    # Get form data
    search_term = request.form.get('search')
    ticker = request.form.get('ticker')
    quantity = request.form.get('quantity')
    
    # Validate the data
    if not ticker or not quantity:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="Please enter both ticker and quantity.", portfolio=portfolio_df)
    
    try:
        quantity = int(quantity)
        if quantity <= 0:
            portfolio_df = get_portfolio()
            return render_template('index.html', message="Quantity must be a positive number.", portfolio=portfolio_df)
    except ValueError:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="Invalid quantity entered.", portfolio=portfolio_df)
    
    # Load current portfolio
    portfolio_df = get_portfolio()
    
    # Add current date
    current_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Check if ticker already exists in portfolio
    if not portfolio_df.empty and ticker.upper() in portfolio_df['Ticker'].str.upper().values:
        # Update existing ticker quantity
        portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Quantity'] += quantity
        portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Date_Added'] = current_date
        message = f"Updated {ticker.upper()}: added {quantity} more shares"
    else:
        # Add new stock to portfolio
        new_stock = pd.DataFrame({
            'Ticker': [ticker.upper()],
            'Quantity': [quantity],
            'Date_Added': [current_date]
        })
        portfolio_df = pd.concat([portfolio_df, new_stock], ignore_index=True)
        message = f"Successfully added {quantity} shares of {ticker.upper()}"
    
    # Save updated portfolio to session (only basic data)
    save_portfolio(portfolio_df)
    
    # Reload with fresh market data
    updated_portfolio = get_portfolio()
    
    return render_template('index.html', message=message, portfolio=updated_portfolio)

@routes.route('/clear_portfolio', methods=['POST'])
def clear_portfolio():
    """Clear the entire portfolio"""
    session.pop('portfolio', None)
    return render_template('index.html', message="Portfolio cleared successfully!", portfolio=pd.DataFrame(columns=['Ticker', 'Quantity', 'Date_Added']))

@routes.route('/analytics')
def analytics():
    """Generate portfolio analytics and visualizations using Portfolio class"""
    # Get current portfolio and ensure it's not empty
    portfolio_df = get_portfolio()
    
    if portfolio_df.empty:
        flash("No portfolio data available for analysis.", "warning")
        return redirect(url_for('routes.home'))
    
    # Use the Portfolio class for analytics
    from app.handlers.portfolio import Portfolio
    from app.handlers.analytics import Analytics
    import numpy as np  # Make sure numpy is imported
    
    try:
        # Initialize portfolio with data
        port = Portfolio()
        port.load_portfolio_session(portfolio=portfolio_df)
        port.load_data()
        
        # Create Analytics instance with portfolio
        analytics = Analytics(port)
        
        # Get data needed for the 4 panels in plot_analytics
        comp = analytics.get_composition()
        drawdowns = analytics.get_drawdowns()
        time_series = analytics.get_time_series()
        backtest = analytics.portfolio_backtest()
        metrics_port, metrics_bm = analytics.calculate_risk_metrics()
        
        # Calculate basic portfolio stats - ensure it's a primitive Python float
        if 'Total' in port.data.columns and len(port.data) > 0:
            try:
                total_value = float(port.data['Total'].iloc[-1])
            except (ValueError, TypeError):
                total_value = 0.0
        else:
            total_value = 0.0
        
        # Format data for the template - ensuring all values are JSON serializable
        comp_data = {
            'labels': [str(label) for label in comp.index.tolist()],
            'values': [float(val) for val in comp.values.flatten().tolist()]
        }
        
        time_series_data = {
            'dates': [d.strftime('%Y-%m-%d') for d in time_series.index],
            'portfolio': [float(val) for val in time_series['Total'].tolist()],
            'benchmark': [float(val) for val in time_series['Val'].tolist()]
        }
        
        drawdowns_data = {
            'dates': [d.strftime('%Y-%m-%d') for d in drawdowns.index],
            'values': [float(val) for val in drawdowns.tolist()],
            'max_dd': float(drawdowns.min()),
            'max_dd_date': drawdowns.idxmin().strftime('%Y-%m-%d')
        }
        
        # Process backtest data, ensuring all values are JSON serializable
        backtest['Breach'] = np.where(backtest['Return'] < backtest['VaR'], backtest['Return'], np.nan)
        backtest_data = {
            'dates': [d.strftime('%Y-%m-%d') for d in backtest['Date']],
            'returns': [float(val) if not pd.isna(val) else None for val in backtest['Return'].tolist()],
            'var': [float(val) if not pd.isna(val) else None for val in backtest['VaR'].tolist()],
            'breaches': [float(val) if not pd.isna(val) else None for val in backtest['Breach'].tolist()],
            'current_var': float(backtest['VaR'].iloc[0]) if len(backtest) > 0 else 0.0
        }
        
        # Make sure metrics are serializable
        serialized_metrics_port = {}
        for key, value in metrics_port.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                serialized_metrics_port[key] = value
            else:
                # Convert non-serializable types to appropriate serializable types
                try:
                    serialized_metrics_port[key] = float(value) if hasattr(value, "__float__") else str(value)
                except (ValueError, TypeError):
                    serialized_metrics_port[key] = str(value)
                
        serialized_metrics_bm = {}
        for key, value in metrics_bm.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                serialized_metrics_bm[key] = value
            else:
                # Convert non-serializable types to appropriate serializable types
                try:
                    serialized_metrics_bm[key] = float(value) if hasattr(value, "__float__") else str(value)
                except (ValueError, TypeError):
                    serialized_metrics_bm[key] = str(value)
        
        # Debug statement
        print("Rendering analytics template with serialized data")
        print(f"Total value type: {type(total_value)}")
        
        # Explicitly return the analytics.html template with serialized data
        return render_template(
            'analytics.html', 
            comp_data=comp_data,
            time_series_data=time_series_data,
            drawdowns_data=drawdowns_data,
            backtest_data=backtest_data,
            metrics_port=serialized_metrics_port,
            metrics_bm=serialized_metrics_bm,
            total_value=total_value  # This is now guaranteed to be a primitive float
        )
    
    except Exception as e:
        import traceback
        error_msg = f"Error generating analytics: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        flash(f"Error generating analytics: {str(e)}", "danger")
        return redirect(url_for('routes.home'))

@routes.route('/macro', methods=['GET', 'POST'])
def macro():
    from app.handlers.benchmark import BenchMark
    from datetime import datetime
    
    # Check if this is a refresh request
    is_refresh = request.method == 'POST' or request.args.get('refresh') == 'true'
    
    # Initialize benchmark handler
    bm = BenchMark()

    # Convert drawdowns to list format
    bm_drawdowns = []
    bm_drawdowns_series = bm.get_drawdowns()
    if bm_drawdowns_series is not None and not bm_drawdowns_series.empty:
        for date, drawdown_value in bm_drawdowns_series.items():
            bm_drawdowns.append({
                'date': date.strftime('%Y-%m-%d'),
                'drawdown': float(drawdown_value/100)
            })

    
    # Compute metrics and get drawdowns (these will be called fresh each time)
    bm_data = bm.compute_metrics()
    long_av = bm_data['ret'].mean()
    std_long = bm_data['ret'].std()
    sigma_up = long_av + std_long
    sigma_down = long_av - std_long
    
    # Initialize bm_data_dict
    bm_data_dict = {}

    # Add sigma values to bm_data_dict
    bm_data_dict['long_av'] = float(long_av * 100)  # Convert to percentage
    bm_data_dict['sigma_up'] = float(sigma_up * 100)  # Convert to percentage
    bm_data_dict['sigma_down'] = float(sigma_down * 100)  # Convert to percentage

    # Get moving averages data and momentum data (last 500 days)
    try:
        if bm_data is not None and hasattr(bm_data, 'iloc'):  # It's a DataFrame
            # Get last 500 rows of data
            ma_data = bm_data.tail(500).copy()
            
            # Convert dates to strings and add to bm_data_dict
            bm_data_dict['ma_20_dates'] = [date.strftime('%Y-%m-%d') for date in ma_data.index]
            bm_data_dict['ma_20_values'] = ma_data['Ma 20'].tolist()
            bm_data_dict['ma_60_values'] = ma_data['Ma 60'].tolist() 
            bm_data_dict['price_values'] = ma_data['Close'].tolist()
            
            # Extract 1M and 3M momentum data as time series
            if '1M' in ma_data.columns:
                bm_data_dict['momentum_1M'] = ma_data['1M'].tolist()
            if '3M' in ma_data.columns:
                bm_data_dict['momentum_3M'] = ma_data['3M'].tolist()
            
            # Extract returns data as time series
            if 'ret' in ma_data.columns:
                ret_values = ma_data['ret'].tolist()
                bm_data_dict['ret'] = ret_values
                
            elif hasattr(bm_data, 'ret'):
                # If ret is a single value, store it as is
                bm_data_dict['ret'] = bm_data.ret
                print(f"Single ret value extracted: {bm_data.ret}")
            else:
                print("No 'ret' column found in ma_data and no ret attribute in bm_data")
            
            print(f"Successfully extracted MA data: {len(ma_data)} rows")
            print(f"Date range: {ma_data.index[0]} to {ma_data.index[-1]}")
            print(f"Columns in bm_data: {bm_data.columns.tolist()}")
            
    except Exception as e:
        print(f"Error getting moving averages data: {e}")
        print(f"bm_data type: {type(bm_data)}")
        if hasattr(bm_data, 'columns'):
            print(f"bm_data columns: {bm_data.columns.tolist()}")

    # Convert remaining bm_data to dictionary for other metrics (latest values only)
    if bm_data is not None:
        if hasattr(bm_data, 'to_dict'):
            # If it's a pandas DataFrame or Series, convert to dict
            if hasattr(bm_data, 'iloc'):  # DataFrame
                # Get the last row for summary metrics
                if not bm_data.empty:
                    last_row_dict = bm_data.iloc[-1].to_dict()
                    # Only add scalar values, not the time series we already extracted
                    for key, value in last_row_dict.items():
                        if key not in ['1M', '3M','ret','Ma 20', 'Ma 60', 'Close']:
                            bm_data_dict[key] = value
            else:  # Series
                series_dict = bm_data.to_dict()
                bm_data_dict.update(series_dict)
        elif isinstance(bm_data, dict):
            # If it's already a dictionary, use as is
            bm_data_dict.update(bm_data)

    # Add refresh status to the data
    if is_refresh:
        bm_data_dict['refreshed'] = True
        bm_data_dict['refresh_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    print(f"Final bm_data_dict keys: {list(bm_data_dict.keys())}")
    return render_template('macro.html', bm_data=bm_data_dict, bm_drawdowns=bm_drawdowns)

# Add a dedicated refresh endpoint for AJAX calls (optional)
@routes.route('/macro/refresh', methods=['POST'])
def macro_refresh():
    """Dedicated endpoint for refreshing macro data via AJAX"""
    from app.handlers.benchmark import BenchMark
    
    try:
        # Initialize benchmark handler and fetch fresh data
        bm = BenchMark()
        bm_data = bm.compute_metrics()
        bm_drawdowns_series = bm.get_drawdowns()
        
        # Convert drawdowns to list format
        bm_drawdowns = []
        if bm_drawdowns_series is not None and not bm_drawdowns_series.empty:
            for date, drawdown_value in bm_drawdowns_series.items():
                bm_drawdowns.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'drawdown': float(drawdown_value/100)
                })

        # Convert bm_data to dictionary
        if bm_data is not None:
            if hasattr(bm_data, 'to_dict'):
                if hasattr(bm_data, 'iloc'):  # DataFrame
                    bm_data_dict = bm_data.to_dict('records')[0] if not bm_data.empty else {}
                else:  # Series
                    bm_data_dict = bm_data.to_dict()
            elif isinstance(bm_data, dict):
                bm_data_dict = bm_data
            else:
                bm_data_dict = {}
        else:
            bm_data_dict = {}

        # Add success status
        bm_data_dict['refreshed'] = True
        bm_data_dict['refresh_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        return render_template('macro.html', bm_data=bm_data_dict, bm_drawdowns=bm_drawdowns)
        
    except Exception as e:
        # Return error response
        error_data = {
            'error': True,
            'error_message': str(e),
            'refresh_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        return render_template('macro.html', bm_data=error_data, bm_drawdowns=[])

@routes.route('/global')
def global_page():
    from app.handlers.macro import Macros

    mac = Macros(window=1000)

    # 1) Prepare series (no plotting calcs in template)
    mdata = mac.prepare_macros_data(terms=('US 10Y', 'US 3m'))

    def series_to_labels_values(s: pd.Series):
        s = s.dropna()
        labels = [idx.strftime('%Y-%m-%d') for idx in s.index]
        values = [float(v) for v in s.values]
        return labels, values

    # Term spread
    ts_labels, ts_values = series_to_labels_values(mdata['term_spread'])

    # US 10Y & 3m aligned (inner join by index)
    us10 = mdata['US 10Y'].dropna()
    us3m = mdata['US 3m'].dropna()
    aligned = pd.concat([us10.rename(columns={'^TNX':'US 10Y'}), us3m.rename(columns={'^IRX':'US 3m'})], axis=1).dropna()

    # aligned = pd.concat([us10.rename('US10'), us3m.rename('US3M')], axis=1).dropna()
    us_labels = [idx.strftime('%Y-%m-%d') for idx in aligned.index]
    us10_values = [float(v) for v in aligned['US 10Y'].values]
    us3m_values = [float(v) for v in aligned['US 3m'].values]

    sp_labels, sp_values = series_to_labels_values(mdata['SP500'])
    dx_labels, dx_values = series_to_labels_values(mdata['Dollar'])
    cm_labels, cm_values = series_to_labels_values(mdata['Comm'])
    au_labels, au_values = series_to_labels_values(mdata['Gold'])

    macros_payload = {
        'term_spread': {'labels': ts_labels, 'values': ts_values},
        'us_rates': {'labels': us_labels, 'us10y': us10_values, 'us3m': us3m_values},
        'sp500': {'labels': sp_labels, 'values': sp_values},
        'dollar': {'labels': dx_labels, 'values': dx_values},
        'comm': {'labels': cm_labels, 'values': cm_values},
        'gold': {'labels': au_labels, 'values': au_values},
    }

    # 2) Prepare compare (momentum & risk-return) points only
    cdata = mac.prepare_macro_compare_data(period=60, shift_days_past=10, momentum_scale=(4, 12))
    assets = cdata['assets']
    colors = cdata['colors']

    # Build arrays aligned by asset index
    def points_from_map(dct, keyx=0, keyy=1):
        pts, lab, cols = [], [], []
        for a in assets:
            x, y = dct.get(a, (np.nan, np.nan))
            if pd.isna(x) or pd.isna(y):
                continue
            pts.append({'x': float(x), 'y': float(y)})
            lab.append(a)
            cols.append(colors.get(a, 'black'))
        return pts, lab, cols

    mom_curr_pts, mom_labels, mom_colors = points_from_map(cdata['momentum_current'])
    mom_past_pts, _, _ = points_from_map(cdata['momentum_past'])

    rr_curr_pts, rr_labels, rr_colors = points_from_map(cdata['risk_current'])
    rr_past_pts, _, _ = points_from_map(cdata['risk_past'])

    compare_payload = {
        'momentum': {
            'current': {'points': mom_curr_pts, 'labels': mom_labels, 'colors': mom_colors},
            'past': {'points': mom_past_pts},
        },
        'risk_return': {
            'current': {'points': rr_curr_pts, 'labels': rr_labels, 'colors': rr_colors},
            'past': {'points': rr_past_pts},
        }
    }

    return render_template('global.html', macros=macros_payload, compare=compare_payload)

@routes.route('/aboutus')
def aboutus():
    return render_template('aboutus.html')

@routes.route('/add_one_stock', methods=['POST'])
def add_one_stock():
    """Add 1 share to an existing stock"""
    ticker = request.form.get('ticker')
    
    if not ticker:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="Invalid ticker.", portfolio=portfolio_df)
    
    # Load current portfolio
    portfolio_df = get_portfolio()
    
    if portfolio_df.empty or ticker.upper() not in portfolio_df['Ticker'].str.upper().values:
        updated_portfolio = get_portfolio()
        return render_template('index.html', message=f"Stock {ticker.upper()} not found in portfolio.", portfolio=updated_portfolio)
    
    # Add 1 share to existing stock
    current_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Quantity'] += 1
    portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Date_Added'] = current_date
    
    # Save updated portfolio
    save_portfolio(portfolio_df)
    
    # Reload with fresh market data
    updated_portfolio = get_portfolio()
    message = f"Added 1 share to {ticker.upper()}"
    return render_template('index.html', message=message, portfolio=updated_portfolio)

@routes.route('/remove_one_stock', methods=['POST'])
def remove_one_stock():
    """Remove 1 share from an existing stock"""
    ticker = request.form.get('ticker')
    
    if not ticker:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="Invalid ticker.", portfolio=portfolio_df)
    
    # Load current portfolio
    portfolio_df = get_portfolio()
    
    if portfolio_df.empty or ticker.upper() not in portfolio_df['Ticker'].str.upper().values:
        updated_portfolio = get_portfolio()
        return render_template('index.html', message=f"Stock {ticker.upper()} not found in portfolio.", portfolio=updated_portfolio)
    
    # Get current quantity
    current_qty = portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Quantity'].iloc[0]
    
    if current_qty <= 1:
        updated_portfolio = get_portfolio()
        return render_template('index.html', message=f"Cannot remove share. {ticker.upper()} has only 1 share left. Use Clear to remove entirely.", portfolio=updated_portfolio)
    
    # Remove 1 share from existing stock
    current_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Quantity'] -= 1
    portfolio_df.loc[portfolio_df['Ticker'].str.upper() == ticker.upper(), 'Date_Added'] = current_date
    
    # Save updated portfolio
    save_portfolio(portfolio_df)
    
    # Reload with fresh market data
    updated_portfolio = get_portfolio()
    message = f"Removed 1 share from {ticker.upper()}"
    return render_template('index.html', message=message, portfolio=updated_portfolio)

@routes.route('/clear_stock', methods=['POST'])
def clear_stock():
    """Remove all shares of a specific stock"""
    ticker = request.form.get('ticker')
    
    if not ticker:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="Invalid ticker.", portfolio=portfolio_df)
    
    # Load current portfolio
    portfolio_df = get_portfolio()
    
    if portfolio_df.empty or ticker.upper() not in portfolio_df['Ticker'].str.upper().values:
        updated_portfolio = get_portfolio()
        return render_template('index.html', message=f"Stock {ticker.upper()} not found in portfolio.", portfolio=updated_portfolio)
    
    # Remove the stock entirely
    portfolio_df = portfolio_df[portfolio_df['Ticker'].str.upper() != ticker.upper()]
    
    # Save updated portfolio
    save_portfolio(portfolio_df)
    
    # Reload with fresh market data
    updated_portfolio = get_portfolio()
    message = f"Removed all shares of {ticker.upper()} from portfolio"
    return render_template('index.html', message=message, portfolio=updated_portfolio)

@routes.route('/save_portfolio_csv', methods=['POST'])
def save_portfolio_csv():
    """Save current portfolio as a downloadable CSV file or to server"""
    portfolio_df = get_portfolio()
    
    if (portfolio_df.empty):
        flash("No portfolio to save.", "warning")
        return redirect(url_for('routes.home'))
    
    # Get form data
    portfolio_name = request.form.get('portfolio_name', '').strip()
    save_location = request.form.get('save_location', 'server')
    file_format = request.form.get('file_format', 'csv')
    
    if not portfolio_name:
        flash("Please provide a portfolio name.", "warning")
        return redirect(url_for('routes.home'))
    
    # Clean the filename
    safe_filename = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in portfolio_name)
    safe_filename = safe_filename.replace(' ', '_')
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{safe_filename}_{timestamp}.{file_format}"
    
    try:
        # Include the essential columns + Name column
        basic_columns = ['Ticker', 'Quantity', 'Date_Added', 'Name'] 
        
        # Check which columns are available and create export dataframe
        available_columns = [col for col in basic_columns if col in portfolio_df.columns]
        export_df = portfolio_df[available_columns].copy()
        
        # Format the date for readability
        if 'Date_Added' in export_df.columns:
            export_df['Date_Added'] = pd.to_datetime(export_df['Date_Added']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        # OPTION 1: Save to server
        if save_location == 'server':
            # Create directory if it doesn't exist
            save_dir = os.path.join(os.getcwd(), 'saved_portfolios')
            os.makedirs(save_dir, exist_ok=True)
            
            if file_format == 'csv':
                file_path = os.path.join(save_dir, filename)
                export_df.to_csv(file_path, index=False)
            else:  # JSON
                file_path = os.path.join(save_dir, filename)
                export_df.to_json(file_path, orient='records', indent=2)
            
            flash(f"Portfolio saved to server as '{filename}'", "success")
            return redirect(url_for('routes.home'))
            
        # OPTION 2: Download to device
        else:
            # Create a temporary file
            temp_file = tempfile.NamedTemporaryFile(mode='w', suffix=f'.{file_format}', delete=False, encoding='utf-8')
            
            if file_format == 'csv':
                export_df.to_csv(temp_file, index=False)
                mimetype = 'text/csv'
            else:  # JSON
                export_df.to_json(temp_file, orient='records', indent=2)
                mimetype = 'application/json'
            
            temp_file.close()
            
            # Return the file as a download
            return send_file(
                temp_file.name,
                as_attachment=True,
                download_name=filename,
                mimetype=mimetype
            )
        
    except Exception as e:
        flash(f"Error saving portfolio: {str(e)}", "danger")
        return redirect(url_for('routes.home'))

@routes.route('/load_portfolio_csv', methods=['POST'])
def load_portfolio_csv():
    """Load a portfolio from an uploaded CSV or JSON file"""
    
    if 'portfolio_file' not in request.files:
        portfolio_df = get_portfolio()
        return render_template('index.html', message="No file uploaded.", portfolio=portfolio_df)
    
    file = request.files['portfolio_file']
    if not file or file.filename == '':
        portfolio_df = get_portfolio()
        return render_template('index.html', message="No file selected.", portfolio=portfolio_df)
    
    try:
        # Read the file content
        file_content = file.read().decode('utf-8')
        
        if file.filename.endswith('.csv'):
            # Handle CSV file
            # Skip comment lines that start with #
            lines = file_content.split('\n')
            data_lines = [line for line in lines if not line.strip().startswith('#') and line.strip()]
            csv_content = '\n'.join(data_lines)
            
            # Read CSV data
            portfolio_data_df = pd.read_csv(io.StringIO(csv_content))
            
            # Ensure required columns exist
            required_columns = ['Ticker', 'Quantity']
            if not all(col in portfolio_data_df.columns for col in required_columns):
                portfolio_df = get_portfolio()
                return render_template('index.html', 
                                     message="Invalid CSV file. Must contain 'Ticker' and 'Quantity' columns.", 
                                     portfolio=portfolio_df)
            
            # Convert to the format expected by the session
            portfolio_data = []
            for _, row in portfolio_data_df.iterrows():
                stock_data = {
                    'Ticker': str(row['Ticker']).upper(),
                    'Quantity': int(row['Quantity']),
                    'Date_Added': row.get('Date_Added', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                }
                portfolio_data.append(stock_data)
            
            portfolio_name = f"CSV file: {file.filename}"
            
        elif file.filename.endswith('.json'):
            # Handle JSON file (existing format)
            save_data = json.loads(file_content)
            portfolio_data = save_data.get('portfolio', [])
            portfolio_name = save_data.get('portfolio_name', f"JSON file: {file.filename}")
            
        else:
            portfolio_df = get_portfolio()
            return render_template('index.html', 
                                 message="Unsupported file format. Please upload a CSV or JSON file.", 
                                 portfolio=portfolio_df)
        
        if not portfolio_data:
            portfolio_df = get_portfolio()
            return render_template('index.html', 
                                 message="No portfolio data found in the uploaded file.", 
                                 portfolio=portfolio_df)
        
        # Update session with loaded portfolio
        session['portfolio'] = portfolio_data
        session.permanent = True
        
        # Get enriched portfolio data
        loaded_portfolio = get_portfolio()
        
        message = f"Portfolio '{portfolio_name}' loaded successfully! ({len(portfolio_data)} stocks)"
        return render_template('index.html', message=message, portfolio=loaded_portfolio)
        
    except Exception as e:
        portfolio_df = get_portfolio()
        message = f"Error loading portfolio: {str(e)}"
        return render_template('index.html', message=message, portfolio=portfolio_df)

@routes.route('/load_portfolio', methods=['POST'])
def load_portfolio():
    """
    Loads a portfolio either from a server-stored file (dropdown)
    or an uploaded local file. Stores the result in session.
    Session key: 'portfolio_json' and 'portfolio'
    """
    try:
        # 1) Local file upload takes priority
        file = request.files.get('portfolio_file')
        if file and file.filename:
            df = _df_from_uploaded_file(file)
        else:
            # 2) Server saved portfolio selected by name
            portfolio_name = request.form.get('portfolio_name', '').strip()
            if not portfolio_name:
                flash("No portfolio selected or file uploaded.", "warning")
                return redirect(url_for('routes.home'))
            
            save_dir = os.path.join(os.getcwd(), 'saved_portfolios')
            csv_path = os.path.join(save_dir, f"{portfolio_name}.csv")
            json_path = os.path.join(save_dir, f"{portfolio_name}.json")
            
            if os.path.isfile(csv_path):
                df = pd.read_csv(csv_path)
            elif os.path.isfile(json_path):
                df = pd.read_json(json_path)
            else:
                flash("Saved portfolio file not found.", "danger")
                return redirect(url_for('routes.home'))

        # Basic validation
        if 'Ticker' not in df.columns:
            flash("Loaded file missing 'Ticker' column.", "danger")
            return redirect(url_for('routes.home'))
        
        if 'Quantity' not in df.columns:
            flash("Loaded file missing 'Quantity' column.", "danger")
            return redirect(url_for('routes.home'))
            
        # Ensure Date_Added exists with today's date for missing entries
        today = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        if 'Date_Added' not in df.columns:
            df['Date_Added'] = today
        else:
            df['Date_Added'] = df['Date_Added'].fillna(today)
            
        # Ensure numeric type for quantity
        df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce').fillna(0).astype(int)
        
        # Add Name column if it doesn't exist (will be filled by API later)
        if 'Name' not in df.columns:
            df['Name'] = df['Ticker']  # Default to ticker symbol
        
        # Extract just the basic columns for proper session storage
        # Include Name column in the basic dataframe
        basic_df = df[['Ticker', 'Quantity', 'Date_Added', 'Name']] if 'Name' in df.columns else df[['Ticker', 'Quantity', 'Date_Added']]
        
        # Store in both session formats for compatibility
        session['portfolio'] = basic_df.to_dict('records')
        session.permanent = True
        
        # Also store full data in portfolio_json if you need it elsewhere
        session['portfolio_json'] = df.to_json(orient='records')
        
        flash(f"Portfolio loaded successfully with {len(df)} stocks!", "success")
        return redirect(url_for('routes.home'))
        
    except Exception as e:
        flash(f"Error loading portfolio: {str(e)}", "danger")
        return redirect(url_for('routes.home'))
