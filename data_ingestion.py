import pandas as pd 
import numpy as np 
from Clean import clean_text
import re 
import nltk 
import string 
from nltk.stem import PorterStemmer
porter = PorterStemmer() 
nltk.download('stopwords')
punctuation = string.punctuation 
p = punctuation.replace("$", "").replace("%", "")
from nltk.corpus import stopwords 
english_stopwords = stopwords.words('english')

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

def load_data(path):
    data =  pd.read_csv(path)
    data.drop_duplicates(inplace = True)
    data["Sentence"] = data["Sentence"].apply(clean_text)

    return data 


clean_data = load_data("data.csv")
clean_data.to_csv("clean.csv")
