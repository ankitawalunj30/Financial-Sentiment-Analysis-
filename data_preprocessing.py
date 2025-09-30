import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
import numpy as np 
import joblib

l = LabelEncoder() 
count = CountVectorizer(ngram_range = (1,1), max_features = 5000)


def preprocess_data(path):
    clean = pd.read_csv(path)
    x = clean.drop("Sentiment", axis = 1)
    y = clean["Sentiment"]
    l.fit(y)
    y = l.transform(y)

    return x, y 

def bow(x, y):
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size = 0.25)
    pd.DataFrame(xtest).to_csv("Tesing.csv")
    pd.DataFrame(ytest).to_csv("Testing_Answer.csv")
    count.fit(xtrain["Sentence"])
    joblib.dump(count, "count.joblib")
    xtrain = count.transform(xtrain["Sentence"]).todense()
    xtrain = pd.DataFrame(np.array(xtrain))
    ytrain = pd.DataFrame(ytrain)
    xtrain.to_csv("Training.csv")
    ytrain.to_csv("Training_Answer.csv")


x, y = preprocess_data("clean.csv")
bow(x, y)
