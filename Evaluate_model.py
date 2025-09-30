import numpy as np 
import pandas as pd 
import re 
from sklearn.metrics import accuracy_score
import nltk
import string
from nltk.stem import PorterStemmer
porter = PorterStemmer()
import nltk
nltk.download('stopwords')
punctuation = string.punctuation
p = punctuation.replace("$", "").replace("%", "")
from nltk.corpus import stopwords 
english_stopwords = stopwords.words('english') 
import joblib

count = joblib.load("count.joblib")
model = joblib.load("model.joblib")

def clean_text(x):
    a = x.lower().strip()
    pattern = r'https?://\S+|www\.\S+'
    a = re.sub(pattern, '', a)
    for i in a:
        if i in p:
            a = a.replace(i, "")
    if "%" in a:
        a = a.replace("%", "percent")
    text = nltk.word_tokenize(a)
    for i in text:
        if i in english_stopwords:
            text.remove(i)

    for i in range(len(text)):
        text[i] = porter.stem(text[i])
        
    return " ".join(text)

def evaluate_model(test, t):
    test["Sentence"] = test["Sentence"].apply(clean_text)
    test = count.transform(test["Sentence"])
    ypred = model.predict(test)
    return accuracy_score(t, ypred)



xtest = pd.read_csv("Testing.csv")
ytest = pd.read_csv("Testing_Answer.csv")
xtest.drop(["Unnamed: 0","Unnamed: 0.1"], axis = 1, inplace = True)
ytest.drop("Unnamed: 0", axis = 1, inplace = True)

print(evaluate_model(xtest, ytest))