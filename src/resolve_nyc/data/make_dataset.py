"""
Data ingestion and basic cleaning for ResolveNYC.

Raw data should be read from data/raw/ and any transformed outputs
should be written to data/interim/ or data/processed/.

This file assumes our sample of the NYC 311 Service Request dataset is available in data/raw/

"""


'''
REFER TO data/README.md to understand this file.
-Hong Wei Chen

'''

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def make_trainset() -> None:
    train_path = RAW_DIR / "311_Service_Requests_01012025_02152025.csv"
    train_out = PROCESSED_DIR / 'train_data.csv'

    features = ['Noise', 'HEAT/HOT WATER', 'Illegal Parking', 
                'Blocked Driveway', 'UNSANITARY CONDITION', 
                'PLUMBING', 'Street Condition', 'Abandoned Vehicle',
                'PAINT/PLASTER', 'Water System' ]
    target_column = 'Problem (formerly Complaint Type)'
    samples_per_class = 8000

    train_data = []
    counts = {feature: 0 for feature in features}

    df = pd.read_csv(train_path)
    for feature in features:
        mask = df[target_column].str.contains(feature, case = False, na = False)
        matches = df[mask]
        n_to_sample = min(len(matches), samples_per_class)
        random_subset = matches.sample(n=n_to_sample, random_state=42)
        train_data.append(random_subset)
        counts[feature] += len(random_subset)
    
    final_df = pd.concat(train_data, ignore_index=True)
    final_df.to_csv(train_out, index=False)
    
    print(f"Sampling complete. Total rows: {len(final_df)}")
    print(counts)

def make_testset() -> None:
    test_path = RAW_DIR / "311_Service_Requests_01012024_01152024.csv"
    test_out = PROCESSED_DIR / 'test_data.csv'

    features = ['Noise', 'HEAT/HOT WATER', 'Illegal Parking', 
                'Blocked Driveway', 'UNSANITARY CONDITION', 
                'PLUMBING', 'Street Condition', 'Abandoned Vehicle',
                'PAINT/PLASTER', 'Water System' ]
    target_column = 'Problem (formerly Complaint Type)'
    samples_per_class = 2000

    test_data = []
    counts = {feature: 0 for feature in features}

    df = pd.read_csv(test_path)
    for feature in features:
        mask = df[target_column].str.contains(feature, case = False, na = False)
        matches = df[mask]
        n_to_sample = min(len(matches), samples_per_class)
        random_subset = matches.sample(n=n_to_sample, random_state=42)
        test_data.append(random_subset)
        counts[feature] += len(random_subset)
    
    final_df = pd.concat(test_data, ignore_index=True)
    final_df.to_csv(test_out, index=False)
    
    print(f"Sampling complete. Total rows: {len(final_df)}")
    print(counts)


def make_labeled_data():
    unclean_train = PROCESSED_DIR / 'train_data.csv'
    unclean_test = PROCESSED_DIR / 'test_data.csv'

    labels = [0, 1, 2]

    # create train
    df = pd.read_csv(unclean_train)

    date_format = '%m/%d/%Y %I:%M:%S %p'
    df['Created Date'] = pd.to_datetime(df['Created Date'], format=date_format, errors='coerce')
    df['Closed Date'] = pd.to_datetime(df['Closed Date'], format=date_format, errors='coerce')
    df['Resolution Time (Days)'] = (df['Closed Date'] - df['Created Date']).dt.total_seconds() / (24 * 3600)
    df = df[(df['Resolution Time (Days)'] >= 0) | (df['Resolution Time (Days)'].isna())]
    # divide data into tercile, top mid bot 33%
    df['Label'], bins = pd.qcut(df['Resolution Time (Days)'], q=3, labels=labels, retbins=True)
    # fill unresolved cases with label '3'
    df['Label'] = df['Label'].astype(float).fillna(3).astype(int)
    df.to_csv(PROCESSED_DIR / 'train_labeled.csv', index = False, encoding='utf-8')

    print('train dist')
    print(df['Label'].value_counts().sort_index())

    # create test
    df = pd.read_csv(unclean_test)

    df['Created Date'] = pd.to_datetime(df['Created Date'], format=date_format, errors='coerce')
    df['Closed Date'] = pd.to_datetime(df['Closed Date'], format=date_format, errors='coerce')
    df['Resolution Time (Days)'] = (df['Closed Date'] - df['Created Date']).dt.total_seconds() / (24 * 3600)
    df = df[(df['Resolution Time (Days)'] >= 0) | (df['Resolution Time (Days)'].isna())]

    df['Label'] = pd.cut(df['Resolution Time (Days)'], bins=bins, labels=labels, include_lowest=True)
    # fill unresolved cases with label '3'
    df['Label'] = df['Label'].astype(float).fillna(3).astype(int)
    df.to_csv(PROCESSED_DIR /'test_labeled.csv', index = False, encoding='utf-8')
    
    print('test dist')
    print(df['Label'].value_counts().sort_index())

# making data for base distilbert model             
def make__tercile_base():
    train = PROCESSED_DIR / 'train_labeled.csv'
    test = PROCESSED_DIR / 'test_labeled.csv'

    labels = [0, 1, 2]

    # create train
    df = pd.read_csv(train)
    df = df.dropna(subset=['Problem (formerly Complaint Type)', 'Problem Detail (formerly Descriptor)', 'Agency', 'Borough',  
                'Open Data Channel Type', 'Location Type', 'Created Date'])
    
    construct_train = df[['Problem Detail (formerly Descriptor)', 'Label']]
    construct_train.to_csv(PROCESSED_DIR / 'distilbert_train.csv', index = False, encoding='utf-8')

    print('train dist')
    print(df['Label'].value_counts().sort_index())

    # create test
    df = pd.read_csv(test)
    df = df.dropna(subset=['Problem (formerly Complaint Type)', 'Problem Detail (formerly Descriptor)', 'Agency', 'Borough',  
                'Open Data Channel Type', 'Location Type', 'Created Date'])
    
    construct_test = df[['Problem Detail (formerly Descriptor)', 'Label']]
    construct_test.to_csv(PROCESSED_DIR /'distilbert_test.csv', index = False, encoding='utf-8')
    
    print('test dist')
    print(df['Label'].value_counts().sort_index())

# making data for multimodal distilbert model             
def make__multimodal():
    train = PROCESSED_DIR / 'train_labeled.csv'
    test = PROCESSED_DIR / 'test_labeled.csv'

    usecols = ['Problem (formerly Complaint Type)', 'Problem Detail (formerly Descriptor)', 'Agency', 'Borough',  
                'Open Data Channel Type', 'Location Type', 'Created Date', 'Closed Date']
    
    # create train
    df = pd.read_csv(train, usecols=usecols)

    # dropping rows where cols is empty
    df = df.dropna(subset=['Problem (formerly Complaint Type)', 'Problem Detail (formerly Descriptor)', 'Agency', 'Borough',  
                'Open Data Channel Type', 'Location Type', 'Created Date'])

    # adding features
    df['hour'] = df['Created Date'].dt.hour
    df['day_of_week'] = df['Created Date'].dt.dayofweek
    df['month'] = df['Created Date'].dt.month

    for col, period in [('hour', 24), ('day_of_week', 7), ('month', 12)]:
        df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / period)
        df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / period)

    print('train dist')
    print(df['Label'].value_counts().sort_index())

    df = df.drop(columns = ['Created Date', 'Closed Date', 'Resolution Time (Days)'])
    df.to_csv(PROCESSED_DIR / 'multimodal_train.csv', index = False, encoding='utf-8')

    # create test
    df = pd.read_csv(test, usecols=usecols)

    # dropping rows where usecols is empty
    df = df.dropna(subset=['Problem (formerly Complaint Type)', 'Problem Detail (formerly Descriptor)', 'Agency', 'Borough',  
                'Open Data Channel Type', 'Location Type', 'Created Date'])

    df['hour'] = df['Created Date'].dt.hour
    df['day_of_week'] = df['Created Date'].dt.dayofweek
    df['month'] = df['Created Date'].dt.month

    for col, period in [('hour', 24), ('day_of_week', 7), ('month', 12)]:
        df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / period)
        df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / period)

    print('test dist')
    print(df['Label'].value_counts().sort_index())

    df = df.drop(columns = ['Created Date', 'Closed Date', 'Resolution Time (Days)'])
    df.to_csv(PROCESSED_DIR /'multimodal_test.csv', index = False, encoding='utf-8')
    
    

def example_make_dataset() -> None:

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


    # Call the desired functions when using make data in the terminal:
    # make_trainset() to make train set
    # make_testset() to make test set
    # make_labeled_data() to label train and test set
    # make_tercile_base() to make distilbert data
    # make_multimodal() to make multimodal data
    # each function will produce .csv files containing many data points

    #make_trainset()
    #make_testset()
    #make_labeled_data()
    #make__tercile_base()
    #make__multimodal()


if __name__ == "__main__":
    example_make_dataset()

