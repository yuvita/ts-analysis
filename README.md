TIME SERIES ANALYSIS PLATFORM

A web-based tool to easily explore and analyse time series data (both Raw or Aggregated data). 
Most of data exists is in the time series fashion (data that have time variable). This tools help developer / IT team / general people to quickly see patterns in their time series data.

Step to use:
0) install python >= 3.10 and install required library (pip install -r requirements.txt)

1) Open the web application, or run in local using command : streamlit run app.py. this will automatically open new tab in your browser
2) Upload your tabular data (csv, excel file). it can be Raw or Aggregated data
3) Select data mode (Raw or Aggregated). 
4) Select x axis (datetime column), and y axis (the value)
5) If Raw select configuration on how to aggregate the data (interval, calculation to aggregate y axis)
6) If your data contain multiple time series data, Select categorical axis (optional)
7) Run

As result, you will see some analysis :
1) Time Series Decomposition analysis. Decompose time series data to see the trend, seasonality, and residual.
2) Change Point Analysis. See points where the data turn to different pattern.
3) Outlier Analysis. See points where potential outliers are happen. Current implemented algorithms are Rolling Statistics, LOF (LocalOutlierFactor), Isolation Forest

You can explore your data easily through the interactive graphs to zoom in/out to specify a time interval.