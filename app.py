import streamlit as st
import pandas as pd
import plotly.express as px
import os
from forecast import forecast
from preparation import cleansing
from analysis import analysis

# Load CSS
def load_css(css_file):
    with open(css_file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

file_css = os.path.join('css', 'style.css')
load_css(file_css)

df = None
x_axis = None
time_x_format = None
y_axis = None
categorical = None
mode_file = None
mode_agg = None
interval = None
mode_missing_method = None
constant_missing_method = None

submmited = None

#######################
# Sidebar
with st.sidebar:
    col1, col2, col3 = st.sidebar.columns([1, 2, 1])
    with col2:
        st.image("./attachment/Bluebird_Group_Logo.png", width=180)
    
    st.title('Time Series Analysis')
    
    uploaded_file = st.file_uploader("Choose a file", type=[ "csv", "xlsx", "xls"])
    
    if uploaded_file is not None:
        
        save_dir = "attachment"  # Folder to save files
        os.makedirs(save_dir, exist_ok=True)

        file_path = os.path.join(save_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # read file upload
        if uploaded_file.type == 'text/csv':
            try:
                df = pd.read_csv(file_path, index_col=False)
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, index_col=False, encoding='cp1252')
        else:
            df = pd.read_excel(file_path, index_col=False)
            
        mode_file_list = ['Raw', 'Agg']
        colMode1, colMode2, colMode3 = st.sidebar.columns(3)
        with colMode1:
            mode_file = st.selectbox('Select a mode file', mode_file_list, index=0)
        with colMode2:
            if mode_file == "Raw":
                intervalInput = st.text_input("Interval", value="1")
        with colMode3:
            if mode_file == "Raw":
                options = ["Second", "Minute", "Hour", "Day", "Week", "Month", "Year"]
                selected_option = st.selectbox(
                    "Choose an option:",                # Label for the dropdown
                    options,                            # Options for the dropdown
                    index=options.index(options[0])     # Default selected option index
                )
        
        if mode_file == "Raw":
            interval = f"{intervalInput}_{selected_option}"

        colAxisX1, colAxisX2 = st.sidebar.columns([1,2])
        with colAxisX1:
            x_axis = st.selectbox('Select X Axis', df.columns, index=0)
            detect_x_format = df[x_axis].head().apply(cleansing.detect_format)
        with colAxisX2:
            time_x_format = st.selectbox("Time Format X", [detect_x_format[1]], disabled=True)

        numeric_columns = df.select_dtypes(include='number').columns.tolist()
        colAxisY1, colAxisY2, colAxisY3 = st.sidebar.columns(3)
        with colAxisY1:
            if numeric_columns:
                y_axis = st.selectbox('Select Y Axis', numeric_columns, index=0)
            else:
                st.error("No numeric columns found in this file. Y Axis requires a numeric column.")
                st.stop()
        with colAxisY2:
            if mode_file == "Raw":
                options = ["sum","mean","max","count"]
                mode_agg = st.selectbox(
                    "Mode Agg",                         # Label for the dropdown
                    options,                            # Options for the dropdown
                    index=options.index(options[0])     # Default selected option index
                )
        with colAxisY3:
            if mode_file == "Raw" and mode_agg != "sum" and mode_agg != "count":
                options = ["constant","interpolate","forward_fill","backward_fill"]
                mode_missing_method = st.selectbox(
                    "Missing Method",                   # Label for the dropdown
                    options,                            # Options for the dropdown
                    index=options.index(options[0])     # Default selected option index
                )
        
        if mode_file == "Raw" and mode_agg != "sum" and mode_agg != "count" and mode_missing_method == "constant":
            constant_missing_method = st.text_input("Constant missing method:", value=15)

        options = ["None"] + df.columns.tolist()
        categorical = st.selectbox('Select Categorical Axis', options)
        submmited = st.button("Submit")

        

#######################
# Dashboard Main Panel
# Add custom HTML and CSS to place the image in the top-right corner
col = st.columns((1.5, 4.5, 2), gap='medium')
if submmited:
    df_clean = cleansing.cleanData(df, x_axis, y_axis, categorical, mode_file, mode_agg, interval, mode_missing_method, constant_missing_method)
    
    print('df_clean')
    print(df_clean)
    print(x_axis, y_axis)
    df_clean[x_axis] = df_clean['x_parsed_final']
    df_clean[y_axis] = df_clean['y_parsed_final']
    if categorical != "None":
        df_clean[categorical] = df_clean['category']
    print(df)
    print(mode_file)

    st.title("Time Series Result Calculation")
    if mode_file == "Raw":
    # forecast.forecast_content(df, x_axis, y_axis, [categorical])
        analysis.analysis_content(df_clean, x_axis, y_axis, categorical)
    else:
        analysis.analysis_content(df_clean, x_axis, y_axis, categorical)
