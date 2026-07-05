import pandas as pd
from prophet import Prophet
from pmdarima import auto_arima
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.tsa.stattools import acf
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def split_data(df, datetime_col, train_size=0.8):
    """
    Split data into training and testing based on the specified train size (80% train, 20% test)
    while preserving the time sequence.
    """
    # Ensure data is sorted by datetime in ascending order
    df = df.sort_values(by=datetime_col)

    # Calculate the split index
    split_idx = int(len(df) * train_size)

    # Split the data into training and testing sets
    train_data = df.iloc[:split_idx]
    test_data = df.iloc[split_idx:]

    return train_data, test_data

def detect_seasonality(data, max_lag=365):
    """
    Detect seasonality in a time series using ACF.
    
    Parameters:
    - data: Time series values (numpy array or pandas Series)
    - max_lag: Maximum lag to check for seasonality
    
    Returns:
    - seasonality: Detected seasonality period (int). Returns 1 if no seasonality detected.
    """
    autocorr = acf(data, nlags=max_lag, fft=True)
    # Find peaks in the autocorrelation
    peaks = (autocorr > 0.5).nonzero()[0]  # Adjust threshold as needed
    if len(peaks) > 1:
        return peaks[1]  # First significant peak is the seasonality
    return 1  # Default to no seasonality

def create_lag_features(data, value_col, lags):
    df = pd.DataFrame(data)
    for lag in range(1, lags + 1):
        df[f'lag_{lag}'] = df[value_col].shift(lag)
    df.dropna(inplace=True)  # Remove rows with NaN values
    return df

# Naïve Forecast
def naive_forecast(train, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_cols):
    df = train.iloc[-(forecast_horizon+1):]
    df = df.sort_values(datetime_col)

    last_datetime = df.index[0]
    future_dates = pd.date_range(start=last_datetime, periods=forecast_horizon + 1, freq=forecast_interval)[1:]
    # print(train[col].iloc[0] for col in categorical_cols)
    return pd.DataFrame({
        **{col: train[col].iloc[0] for col in categorical_cols},
        datetime_col: future_dates,
        'yhat': df[value_col].shift(1).dropna().tolist()
    })

# Moving Average Forecast
def moving_average_forecast(train, forecast_horizon, forecast_interval, window=5):
    moving_avg = train[value_col].rolling(window=window).mean().iloc[-1]
    last_datetime = train.index[-1]
    future_dates = pd.date_range(start=last_datetime, periods=forecast_horizon + 1, freq=forecast_interval)[1:]
    return pd.DataFrame({
        **{col: train[col].iloc[0] for col in categorical_cols},
        'datetime': future_dates,
        'yhat': [moving_avg] * forecast_horizon
    })

# Prophet Forecast
def prophet_forecast(train, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_cols):
    # df = train.drop(columns=[value_col] + list(train.columns.difference([datetime_col, value_col])))
    # print(train)
    df = train.reset_index()
    df = df[[datetime_col,value_col]]
    df.columns = ['ds', 'y'] 
    X_train, X_test = df.iloc[:-forecast_horizon], df.iloc[-forecast_horizon:]
    model = Prophet()
    model.fit(X_train[['ds', 'y']])
    future = model.make_future_dataframe(periods=forecast_horizon, freq=forecast_interval)
    forecast = model.predict(future)
    return pd.DataFrame({
        **{col: train[col].iloc[0] for col in categorical_cols},
        datetime_col: forecast['ds'].tail(forecast_horizon).reset_index(drop=True),
        'yhat': forecast['yhat'].tail(forecast_horizon).reset_index(drop=True)
    })

# SARIMA Forecast
def sarima_forecast(train, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_cols, max_lag=365):
    seasonal_period = detect_seasonality(train[value_col], max_lag=max_lag)
    model = auto_arima(train[value_col], seasonal=True, m=seasonal_period, trace=False, error_action='ignore', suppress_warnings=True)
    forecast = model.predict(n_periods=forecast_horizon)
    last_datetime = train.index[-1]
    future_dates = pd.date_range(start=last_datetime, periods=forecast_horizon + 1, freq=forecast_interval)[1:]
    return pd.DataFrame({
        **{col: train[col].iloc[0] for col in categorical_cols},
        datetime_col: future_dates,
        'yhat': forecast
    })

# ML-Based Forecast (CatBoost, XGBoost, LightGBM)
def ml_forecast(train, forecast_horizon, model_type, forecast_interval, datetime_col, value_col, max_lags=24):
    # Create lag features
    df = create_lag_features(train, value_col=value_col, lags=max_lags)

    df = df.reset_index()

    # Extract additional temporal features
    df['hour'] = df[datetime_col].dt.hour
    df['minute'] = df[datetime_col].dt.minute
    df['month'] = df[datetime_col].dt.month
    df['week'] = df[datetime_col].dt.isocalendar().week
    df.set_index(datetime_col, inplace=True)
    # print(df)

    # Exclude categorical columns from the training input
    X = df.drop(columns=[value_col] + list(train.columns.difference([datetime_col, value_col])))
    y = df[value_col]

    # Split data into training and testing sets
    X_train, X_test = X.iloc[:-forecast_horizon], X.iloc[-forecast_horizon:]
    y_train = y.iloc[:-forecast_horizon]

    # Select the model
    if model_type == 'catboost':
        model = CatBoostRegressor(verbose=0)
    elif model_type == 'xgboost':
        model = XGBRegressor()
    elif model_type == 'lightgbm':
        model = LGBMRegressor(verbose=-1)
    else:
        raise ValueError("Invalid model_type.")

    # Train and predict
    model.fit(X_train, y_train)
    forecast = model.predict(X_test)

    # Generate future dates
    last_datetime = X_train.index[-1]
    future_dates = pd.date_range(start=last_datetime, periods=forecast_horizon + 1, freq=forecast_interval)[1:]

    # Prepare forecast output
    return pd.DataFrame({
        **{col: train[col].iloc[0] for col in train.columns.difference([datetime_col, value_col])},
        datetime_col: future_dates,
        'yhat': forecast
    })


# Generate Forecast Table for Multiple Categorical Groups
def generate_forecast_table(df, model_names, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_col, **kwargs):
    forecasts = []

    # Loop through each model name and process
    for model_name in model_names:
        model_forecasts = []  # Store forecasts for the current model

        # Loop through each group in the DataFrame
        for group_values, group_data in df.groupby(list(df.columns.difference([datetime_col, value_col]))):
            # Extract categorical values for the group
            group_categoricals = dict(zip(group_data.columns.difference([datetime_col, value_col]), group_values))

            # Generate forecasts based on the model
            if model_name == 'Naive':
                forecast = naive_forecast(group_data, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_col)
            elif model_name == 'MovingAverage':
                forecast = moving_average_forecast(group_data, forecast_horizon, forecast_interval, **kwargs)
            elif model_name == 'Prophet':
                forecast = prophet_forecast(group_data, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_col)
            elif model_name == 'SARIMA':
                forecast = sarima_forecast(group_data, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_col, **kwargs)
            elif model_name in ['CatBoost', 'XGBoost', 'LightGBM']:
                forecast = ml_forecast(group_data, forecast_horizon, model_type=model_name.lower(), forecast_interval=forecast_interval, datetime_col=datetime_col, value_col=value_col, **kwargs)
            else:
                raise ValueError(f"Model {model_name} not supported.")

            # Add categorical columns back to the forecast
            for cat_col, cat_val in group_categoricals.items():
                forecast[cat_col] = cat_val

            # Add the model name to the forecast
            forecast['model_name'] = model_name
            model_forecasts.append(forecast)

        # Combine forecasts for the current model
        forecasts.append(pd.concat(model_forecasts, ignore_index=True))

    # Combine results from all models
    return pd.concat(forecasts, ignore_index=True)

def calculate_metrics(group, target_col, predictions_col):
    r2 = r2_score(group[target_col], group[predictions_col])
    rmse = mean_squared_error(group[target_col], group[predictions_col], squared=False)
    mae = mean_absolute_error(group[target_col], group[predictions_col])
    return pd.Series({'R²': r2, 'RMSE': rmse, 'MAE': mae})

def forecast_content(df, datetime_col, value_col, categorical_col):
    if df is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df.set_index(datetime_col, inplace=True)
        
        train_data, test_data = split_data(df, datetime_col)

        model_name =  ['LightGBM','CatBoost','XGBoost','Prophet','Naive']  # Change to 'Naive', 'MovingAverage', 'Prophet', 'SARIMA', 'CatBoost', 'XGBoost', 'LightGBM'
        forecast_horizon = test_data.reset_index()[datetime_col].nunique()
        forecast_interval = '15T'  # 'D' for daily, 'H' for hourly, etc.

        # Generate the forecast table
        forecast_table = generate_forecast_table(df, model_name, forecast_horizon, forecast_interval, datetime_col, value_col, categorical_col)
        # forecast_table.to_csv('forecast_table.csv')
        test_data = test_data.reset_index()
        print(test_data)
        print(forecast_table)
        forecast_table = pd.merge(forecast_table, test_data, left_on=categorical_col+[datetime_col], right_on=categorical_col+[datetime_col], how='inner')[categorical_col + [datetime_col] + ['yhat',value_col] + ['model_name']]
        print(forecast_table)

        forecast_table.to_csv('forecast_table.csv')

        # Group by the 'model' column and apply the function to calculate metrics
        # Usage Example
        target_col = value_col
        predictions_col = 'yhat'

        metrics = forecast_table.groupby('model_name').apply(calculate_metrics, target_col=target_col, predictions_col=predictions_col)
        # metrics = metrics.reset_index(drop=False)

        print(metrics)
