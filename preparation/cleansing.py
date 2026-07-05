import pandas as pd
import sys, re

def detect_format(date_str):
    # formating
    datetime_patterns = [
        (r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", "%Y-%m-%dT%H:%M:%SZ"),    # 2024-11-21T14:30:00Z
        (r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", "%Y-%m-%dT%H:%M:%S"),      # 2024-11-21T14:30:00
        (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", "%Y-%m-%d %H:%M:%S"),      # 2024-11-21 14:30:00
        (r"\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}", "%m/%d/%Y %H:%M"),         # 11/21/2024 14:30
        (r"\d{1,2}-\d{1,2}-\d{4}", "%m-%d-%Y"),                             # 11-21-2024
        (r"\d{4}/\d{1,2}/\d{1,2}", "%Y/%m/%d"),                             # 2024/11/21
        (r"\d{1,2}\.\d{1,2}\.\d{4}", "%d.%m.%Y"),                           # 21.11.2024
        (r"\d{1,2}/\d{1,2}/\d{4}", "%m/%d/%Y"),                             # 11/21/2024
        (r"\d{1,2}/\d{1,2}/\d{2}", "%m/%d/%y"),                             # 11/21/24
        (r"\d{1,2} [A-Za-z]+ \d{4}", "%d %B %Y"),                           # 21 November 2024
        (r"[A-Za-z]+ \d{1,2}, \d{4}", "%B %d, %Y"),                         # November 21, 2024
        (r"\d{8}", "%Y%m%d"),                                               # 20241121
        (r"\w{3}, \d{2} \w{3} \d{4} \d{2}:\d{2}:\d{2}", "%a, %d %b %Y %H:%M:%S"),  # Thu, 21 Nov 2024 14:30:00
        (r"\d{2}:\d{2}:\d{2}", "%H:%M:%S"),                                 # 14:30:00
    ]

    if isinstance(date_str, (str, bytes)):
        for pattern, date_format in datetime_patterns:
            if re.fullmatch(pattern, date_str):
                return date_format
    return "Unknown"

def processRaw(df, x_val, category, mode_agg, interval):
    try:
        df['x_parsed'] = pd.to_datetime(df['x_parsed'])
        
        itv_value = int(interval.lower().split('_')[0])
        
        if interval.lower().split('_')[1] == 'minute':
            itv_min = f'{itv_value}min'
        elif interval.lower().split('_')[1] == 'hour':
            aux_val = itv_value * 60
            itv_min = f'{aux_val}min'
        elif interval.lower().split('_')[1] == 'day':
            aux_val = itv_value * 60 * 24
            itv_min = f'{aux_val}min'
        elif interval.lower().split('_')[1] == 'week':
            aux_val = itv_value * 60 * 24 * 7
            itv_min = f'{aux_val}min'
        elif interval.lower().split('_')[1] == 'month':
            aux_val = itv_value * 60 * 24 * 30
            itv_min = f'{aux_val}min'
        elif interval.lower().split('_')[1] == 'year':
            aux_val = itv_value * 60 * 24 * 365
            itv_min = f'{aux_val}min'
        else:
            itv_min = '1440min'
            

        df.set_index('x_parsed', inplace=True)
        
        if category != "None" and category != "NULL":
            df_agg = df.resample(itv_min).agg({
                category: [mode_agg.lower()]
            }).reset_index()
            
            df_agg = df.groupby(category).resample(itv_min).agg({'y_parsed': mode_agg.lower()})
        else:
            df_agg = df.resample(itv_min).agg({
                'y_parsed': [mode_agg.lower()]
            }).reset_index()
        
        result = {
            'df_agg': df_agg
        }
        # # # print(x_parsed)
        # print(result)
        # print('df_agg')
        # print(df_agg)
        return result
    
    except Exception as e:
        print(f"An error occurred: {e}") 

def cleanData(df, x_val, y_val, category, mode_data, mode_agg, interval, missing_method, constant_missing_method):
    try:
        df = df.dropna(how='all').dropna(axis=1, how='all')
        df.reset_index(drop=True, inplace=True)
        
        df = df.dropna()
        
        df[x_val] = df[x_val].astype(str).replace('T', ' ', regex=True).replace('+00:00', ' ')
        
        # print('detect_format', detect_format)
        df['detected_format'] = df[x_val].apply(detect_format)
        
        
        detected_format = df['detected_format'][0]
        if detected_format == "Unknown":
            df["x_parsed"] = pd.to_datetime(df[x_val], format="mixed", errors="coerce")
        else:
            df["x_parsed"] = pd.to_datetime(df[x_val], format=detected_format, errors="coerce")
        df["x_parsed"] = df["x_parsed"].ffill()
        df["y_parsed"] = df[y_val]
        
        data_final = pd.DataFrame()

        print(' mode_data ', mode_data)
        
        if mode_data.lower() == 'raw':    
            data_agg = processRaw(df, x_val, category, mode_agg, interval)
            df = data_agg['df_agg']      
            df = df.reset_index()
            
            if category != "None" and category != "NULL":
                data_final['x_parsed_final'] = df['x_parsed']
                data_final['y_parsed_final'] = df['y_parsed']
                data_final['category'] = df[category]
            else:
                data_final['x_parsed_final'] = df['x_parsed']
                data_final['y_parsed_final'] = df['y_parsed']
            
        else:
            if category != "None" and category != "NULL":
                data_final['x_parsed_final'] = df['x_parsed']
                data_final['y_parsed_final'] = df['y_parsed']
                data_final['category'] = df[category]
            else:
                data_final['x_parsed_final'] = df['x_parsed']
                data_final['y_parsed_final'] = df['y_parsed']

            print('data_final')
            print(data_final)
            
        
        # # handle if there is NaN value in mode_agg MEAN/MAX/MIN
        if mode_agg is not None:
            if mode_agg.lower() == 'mean' or mode_agg.lower() == 'max' or mode_agg.lower() == 'min':
                total_nan = data_final.isnull().sum().sum()
                
                if total_nan > 0 :
                    if missing_method.lower() == 'constant':
                        data_final['y_parsed_final'] = pd.to_numeric(data_final['y_parsed_final'], errors="coerce").fillna(int(constant_missing_method))
                    elif missing_method.lower() == 'interpolate':
                        data_final['y_parsed_final'] = pd.to_numeric(data_final['y_parsed_final'], errors="coerce").interpolate()
                    elif missing_method.lower() == 'forward_fill':
                        data_final['y_parsed_final'] = pd.to_numeric(data_final['y_parsed_final'], errors="coerce").ffill()
                    elif missing_method.lower() == 'backward_fill':
                        data_final['y_parsed_final'] = pd.to_numeric(data_final['y_parsed_final'], errors="coerce").bfill()
                    else:
                        data_final['y_parsed_final'] = 0
        
        # print(data_final)
        print('data_final 2')
        print(data_final)
        return data_final
        
    except Exception as e:
        print(f"An error occurred: {e}") 

if __name__ == "__main__":
    file_id = sys.argv[1]
    x_val = sys.argv[2]
    y_val = sys.argv[3]
    category = sys.argv[4]
    mode_data = sys.argv[5]
    mode_agg = sys.argv[6]
    interval = sys.argv[7]
    missing_method = sys.argv[8]
    constant_missing_method = sys.argv[9]
    
    df_raw = pd.read_csv(file_id, skip_blank_lines=True, skipinitialspace=True)
    
    cleanData(df_raw, x_val, y_val, category, mode_data, mode_agg, interval, missing_method, constant_missing_method)