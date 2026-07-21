
import pandas as pd

def load_data(file_name):

    data=pd.read_csv(file_name)
    data=data.drop(columns=["Id"])
    data["Species"]=data["Species"].map(
        {"Iris-setosa":0,
         "Iris-versicolor":1,
         "Iris-virginica":2
         }
    )

    X=data.drop(columns=["Species"])
    y=data["Species"]

    X=X.to_numpy()
    y=y.to_numpy()

    return X,y

def normalize(X):

    mean=X.mean(axis=0)
    std=X.std(axis=0)
    return (X-mean)/std