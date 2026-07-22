import pandas as pd
import numpy as np

def load_automobile_data(file_name):
    data = pd.read_csv(file_name)
    
    # Replace ? with NaN
    data = data.replace('?', np.nan)
    
    # Convert numeric columns that are stored as object
    numeric_cols = ['normalized-losses', 'bore', 'stroke', 'horsepower', 
                   'peak-rpm', 'price']
    for col in numeric_cols:
        # converts a column (that might contain like "?" or numbers stored as strings) into real numbers (float or int)
        # error='coerce' means: if Pandas cannot convert a value, turn it into NaN(Not a number) instead of throwing a error
        data[col] = pd.to_numeric(data[col], errors='coerce')

    # removes any rows where the price column has a missing value(NaN)
    data = data.dropna(subset=['price'])
    
    # finds all columns that are currently numeric and saves their names
    numeric_features = data.select_dtypes(include=[np.number]).columns
    for col in numeric_features:
        # skip the price column
        if col != 'price':  # don't fill target
            # for each numeric column, fill missing values(NaN) with median of that column
            data[col] = data[col].fillna(data[col].median())

    categorical_features = ['make', 'fuel-type', 'aspiration', 'num-of-doors',
                           'body-style', 'drive-wheels', 'engine-location',
                           'engine-type', 'num-of-cylinders', 'fuel-system']
    
    numerical_features = ['symboling', 'normalized-losses', 'wheel-base', 'length',
                         'width', 'height', 'curb-weight', 'engine-size', 'bore',
                         'stroke', 'compression-ratio', 'horsepower', 'peak-rpm',
                         'city-mpg', 'highway-mpg']

    # .values=converts the pandas DataFrame into a NumPy array
    # X_num contains only the numeric data(as numbers)
    X_num = data[numerical_features].values
    # X_cat contains only the categorical(text) columns
    X_cat = data[categorical_features]
    
    # One-hot encode categoricals
    # pd.get_dummies()=One-hot encoding
    # why drop_first=True is needed:
    # converts categories into numbers(0s and 1s)
    # create a table for each categorical feature(attribute)
    # If all the preceding categories are 0 (No), that means it absolutely belongs to the final category
    # so it not necessary to create 0 columns in each table
    X_cat_encoded = pd.get_dummies(X_cat, drop_first=True).values
    
    # Combine
    # hstack=horizontal stack
    # glues the numerical features and the encoded categorical features side by side
    X = np.hstack([X_num, X_cat_encoded])
    
    # takes the target column
    # .values, converts it to a NumPy array
    y = data['body-style'].values
    
    return X, y, data.columns


def normalize(X):
    """Standard scaling"""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # avoid division by zero
    return (X - mean) / std