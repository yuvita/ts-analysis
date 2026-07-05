import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ruptures as rpt
import streamlit as st
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

def detect_period_fourier(df, column):
    values = df[column].values
    n = len(values)
    freq = np.fft.fftfreq(n)  # Get frequency bins
    fft_values = np.fft.fft(values)  # Perform Fourier Transform

    # Ignore the zero frequency (DC component)
    freq = freq[1:]
    fft_values = fft_values[1:]

    # Find the dominant frequency
    dominant_frequency = abs(freq[np.argmax(abs(fft_values))])
    print('dominant_frequency ', dominant_frequency)
    if dominant_frequency != 0:
        period = int(1 / dominant_frequency)
        return period
    return None

def decompose_time_series(data, column, model='additive', period=None):
    """
    Decompose a time series into trend, seasonal, and residual components.

    Parameters:
    - data (pd.DataFrame): The time series data with a datetime index.
    - column (str): The column name to decompose.
    - model (str): The type of decomposition ('additive' or 'multiplicative').
    - period (int): The seasonal period. If None, it will be inferred.

    Returns:
    - dict: A dictionary with keys 'trend', 'seasonal', 'residual', and 'observed',
      each containing a pandas DataFrame.
    """
    try:
        decomposition = seasonal_decompose(data[column], model=model, period=period)
        
        components = {
            'trend': pd.DataFrame({column: decomposition.trend}, index=data.index),
            'seasonal': pd.DataFrame({column: decomposition.seasonal}, index=data.index),
            'residual': pd.DataFrame({column: decomposition.resid}, index=data.index),
            'observed': pd.DataFrame({column: decomposition.observed}, index=data.index)
        }

        return components
    except ValueError as e:
        # print(f"Decomposition error: {e}")
        return None

def visualize_components(components, column, cat_col, key):
    """
    Visualize the decomposed time series components using Plotly with improved layout.

    Parameters:
    - components (dict): A dictionary containing 'trend', 'seasonal', 'residual', and 'observed'.
    - column (str): The name of the column to plot.
    """
    # Create a subplot with 4 rows and 1 column
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, 
        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
        vertical_spacing=0.1  # Increase spacing between subplots
    )

    # Observed
    fig.add_trace(
        go.Scatter(
            x=components['observed'].index, 
            y=components['observed'][column],
            mode='lines', 
            name='Observed',
            line=dict(color='blue')
        ),
        row=1, col=1
    )

    # Trend
    fig.add_trace(
        go.Scatter(
            x=components['trend'].index, 
            y=components['trend'][column],
            mode='lines', 
            name='Trend',
            line=dict(color='orange')
        ),
        row=2, col=1
    )

    # Seasonal
    fig.add_trace(
        go.Scatter(
            x=components['seasonal'].index, 
            y=components['seasonal'][column],
            mode='lines', 
            name='Seasonal',
            line=dict(color='green')
        ),
        row=3, col=1
    )

    # Residual
    fig.add_trace(
        go.Scatter(
            x=components['residual'].index, 
            y=components['residual'][column],
            mode='lines', 
            name='Residual',
            line=dict(color='red')
        ),
        row=4, col=1
    )

    # Update layout for better readability
    if cat_col != None:
        title = f"Decomposed Time Series Components {cat_col}"
    else:
        title = f"Decomposed Time Series Components"
    fig.update_layout(
        height=1000,  # Increase height to avoid overlap
        width=1000,
        title_text=title,
        # annotations=[dict(x=0.5, y=1, text=f"Category, {cat_col}", showarrow=False, xref="paper", yref="paper", font=dict(size=16))],
        template='plotly_white',
        showlegend=False,
        margin=dict(t=90, b=50, l=0, r=50)  # Adjust margins
    )

    # Add x-axis and y-axis labels
    fig.update_xaxes(title_text="Datetime", row=4, col=1)
    fig.update_yaxes(title_text=column, row=1, col=1)
    fig.update_yaxes(title_text="Trend", row=2, col=1)
    fig.update_yaxes(title_text="Seasonal", row=3, col=1)
    fig.update_yaxes(title_text="Residual", row=4, col=1)

    # Show the plot
    # fig.show()
    st.plotly_chart(fig, key=key)

def detect_change_points(data, column, model="l2", penalty=10):
    """
    Detect change points in the time series data.

    Parameters:
    - data (pd.DataFrame): The input data with a datetime index.
    - column (str): The column name containing the time series values.
    - model (str): The model for change point detection ("l2", "rbf", "linear", etc.)
    - penalty (float): The penalty value for detecting change points.

    Returns:
    - list: List of indices where change points occur.
    """
    # Prepare data
    values = data[column].dropna().values

    print('values')
    print(values)

    # Change point detection using Pelt method from ruptures
    algo = rpt.Pelt(model=model).fit(values)
    change_points = algo.predict(pen=penalty)

    return change_points

def visualize_change_points(data, column, cat_col, change_points, key):
    """
    Visualize the original time series with change points using Plotly.

    Parameters:
    - data (pd.DataFrame): The input data with a datetime index.
    - column (str): The column name containing the time series values.
    - change_points (list): List of indices where change points occur.
    """
    # Create the plot for the original time series
    fig = go.Figure()

    # Add the original time series data
    fig.add_trace(
        go.Scatter(
            x=data.index, 
            y=data[column],
            mode='lines', 
            name='Observed',
            line=dict(color='blue')
        )
    )

    # Highlight the detected change points with vertical dashed lines
    for change_point in change_points:
        # Use the datetime index of the change point from the original DataFrame
        change_point_time = data.index[change_point]
        
        fig.add_trace(
            go.Scatter(
                x=[change_point_time] * 2,  # x-coordinates are the same for the vertical line
                y=[min(data[column]), max(data[column])],
                mode='lines',
                line=dict(color='black', dash='dash'),
                name="Change Point"
            )
        )

    # Update layout for better readability
    if cat_col != None:
        title = f"Time Series with Change Points {cat_col}"
    else:
        title = f"Time Series with Change Points"
    fig.update_layout(
        height=600, 
        width=1000,
        title=title,
        template='plotly_white',
        showlegend=False,
        margin=dict(t=90, b=50, l=0, r=50)  # Adjust margins
    )

    # Add x-axis and y-axis labels
    fig.update_xaxes(title_text="Datetime")
    fig.update_yaxes(title_text=column)

    # Show the plot
    st.plotly_chart(fig, key=key)




def detect_outliers_single_category(
    df, value_col, rolling_window=7, std_multiplier=2, 
    lof_neighbors=20, lof_contamination=0.05, 
    iso_n_estimators=100, iso_contamination=0.05, iso_random_state=42
):
    """
    Detect outliers for a single category in time series data using Rolling Statistics, LOF, and Isolation Forest.
    """
    data = df.copy()

    # Rolling statistics
    data['rolling_mean'] = data[value_col].rolling(window=rolling_window).mean()
    data['rolling_std'] = data[value_col].rolling(window=rolling_window).std()
    data['rolling_outlier'] = (
        (data[value_col] > data['rolling_mean'] + std_multiplier * data['rolling_std']) |
        (data[value_col] < data['rolling_mean'] - std_multiplier * data['rolling_std'])
    )

    # Local Outlier Factor (LOF)
    lof_model = LocalOutlierFactor(n_neighbors=lof_neighbors, contamination=lof_contamination)
    data['LOF_score'] = lof_model.fit_predict(data[[value_col]])
    data['LOF_outlier'] = data['LOF_score'] == -1  # LOF score of -1 indicates an outlier

    # Isolation Forest
    iso_model = IsolationForest(
        n_estimators=iso_n_estimators, 
        contamination=iso_contamination, 
        random_state=iso_random_state
    )
    data['IF_score'] = iso_model.fit_predict(data[[value_col]])
    data['IF_outlier'] = data['IF_score'] == -1  # IF score of -1 indicates an outlier

    return data




def visualize_outliers_single_category(
    processed_data, value_col, category_name=None, key=None
):
    """
    Visualize outliers for a single category using pre-processed data.
    """
    fig = go.Figure()

    # Plot raw values
    fig.add_trace(go.Scatter(
        x=processed_data.index, y=processed_data[value_col],
        mode='lines+markers', name='Values',
        marker=dict(size=6, color='blue')
    ))

    # Plot rolling outliers
    fig.add_trace(go.Scatter(
        x=processed_data[processed_data['rolling_outlier']].index, 
        y=processed_data[processed_data['rolling_outlier']][value_col],
        mode='markers', name='Rolling Outliers',
        marker=dict(size=8, color='orange')
    ))

    # Plot LOF outliers
    fig.add_trace(go.Scatter(
        x=processed_data[processed_data['LOF_outlier']].index, 
        y=processed_data[processed_data['LOF_outlier']][value_col],
        mode='markers', name='LOF Outliers',
        marker=dict(size=10, color='red', symbol='x')
    ))

    # Plot Isolation Forest outliers
    fig.add_trace(go.Scatter(
        x=processed_data[processed_data['IF_outlier']].index, 
        y=processed_data[processed_data['IF_outlier']][value_col],
        mode='markers', name='Isolation Forest Outliers',
        marker=dict(size=10, color='purple', symbol='triangle-up')
    ))

    # Add rolling mean for reference
    fig.add_trace(go.Scatter(
        x=processed_data.index, y=processed_data['rolling_mean'],
        mode='lines', name='Rolling Mean',
        line=dict(color='green', dash='dash')
    ))

    # Update layout
    fig.update_layout(
        title=f"Outlier Detection for Category: {category_name}" if category_name else "Outlier Detection",
        xaxis_title="Date",
        yaxis_title=value_col.capitalize(),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    # Show the plot
    st.plotly_chart(fig, key=key)

def main_outlier_detection(
    df, value_col, current_category, category_col, rolling_window=7, 
    std_multiplier=2, lof_neighbors=20, lof_contamination=0.05, 
    iso_n_estimators=100, iso_contamination=0.05, iso_random_state=42, 
    key=None, datetime_col=None
):
    """
    Main function to detect and visualize outliers for each unique category.
    """
    counter = 0  # Initialize counter for visualization keys

    # Filter data for the current category if applicable
    if category_col != 'None':
        category_data = df[df[category_col] == current_category].set_index(datetime_col)
    else:
        category_data = df.set_index(datetime_col)
    
    # Detect outliers using Rolling Statistics, LOF, and Isolation Forest
    processed_data = detect_outliers_single_category(
        df=category_data,
        value_col=value_col,
        rolling_window=rolling_window,
        std_multiplier=std_multiplier,
        lof_neighbors=lof_neighbors,
        lof_contamination=lof_contamination,
        iso_n_estimators=iso_n_estimators,
        iso_contamination=iso_contamination,
        iso_random_state=iso_random_state
    )
    
    # Debugging outputs
    print('main_outlier_detection')
    print(f"Current Category: {current_category}")
    print(f"Counter: {counter}")
    
    # Visualize results
    visualize_outliers_single_category(
        processed_data=processed_data,
        value_col=value_col,
        category_name=current_category,
        key=f'd{key}{counter}'
    )

def analysis_content(df, datetime_col, value_col, categorical_col):
    if df is not None:
        print('df is not none')
        if categorical_col != 'None':
            print('ada categorical')
            counter = 0
            for cat_col in df[categorical_col].unique():
                st.write(f"Category {cat_col}")
                print(f"Time series decomposition for {cat_col}")
                df_cat = df[df[categorical_col] == cat_col].reset_index().set_index(datetime_col)
                period_fft = detect_period_fourier(df_cat, value_col)
                print(f"Detected period (Fourier): {period_fft}")
                
                # Decompose the time series
                components = decompose_time_series(df_cat, value_col, model='additive', period=period_fft)
                print('components ', components)
                # Visualize the components
                if components != None:
                    print('visualize_components')
                    visualize_components(components, value_col, cat_col, key=f'a{counter}')

                change_points = detect_change_points(df_cat, value_col, model="l2", penalty=10)
                print('change point detection')
                print(change_points)

                # Visualize with Plotly
                visualize_change_points(df_cat, value_col, cat_col, change_points[0:-1], key=f'b{counter}')

                main_outlier_detection(
                    df=df,
                    value_col=value_col,
                    current_category=cat_col,
                    category_col=categorical_col,
                    rolling_window=7,
                    std_multiplier=2,
                    lof_neighbors=20,
                    lof_contamination=0.05,
                    key=counter,
                    datetime_col=datetime_col

                )

                counter = counter + 1

        else:
            cat_col =  None
            counter = 0
            print(f"Time series decomposition")
            df_cat = df.set_index(datetime_col)
            period_fft = detect_period_fourier(df_cat, value_col)
            print(f"Detected period (Fourier): {period_fft}")
            
            # Decompose the time series
            components = decompose_time_series(df_cat, value_col, model='additive', period=period_fft)
            if components != None:
                # Visualize the components
                visualize_components(components, value_col, cat_col, key=f'a{counter}')

            change_points = detect_change_points(df_cat, value_col, model="l2", penalty=10)
            print('change point detection')
            print(change_points)

            # Visualize with Plotly
            visualize_change_points(df_cat, value_col, cat_col, change_points[0:-1], key=f'b{counter}')

            main_outlier_detection(
                df=df,
                value_col=value_col,
                current_category=cat_col,
                category_col=categorical_col,
                rolling_window=7,
                std_multiplier=2,
                lof_neighbors=20,
                lof_contamination=0.05,
                iso_n_estimators=100, 
                iso_contamination=0.05, 
                iso_random_state=42, 
                key=counter,
                datetime_col=datetime_col
            )
