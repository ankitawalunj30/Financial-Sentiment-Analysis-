from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.naive_bayes import GaussianNB, MultinomialNB,BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model  import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold 
import numpy as np 
import pandas as pd
import joblib 


g = GaussianNB()
m = MultinomialNB()
b = BernoulliNB()
r = RandomForestClassifier()
gr = GradientBoostingClassifier()
lr = LogisticRegression()

models = [g, m, b, r, gr, lr]

def train_models(xtrain, ytrain):
    Stratified = StratifiedKFold(n_splits = 5)
    mean_scores = []
    for i in models:
        scores = cross_val_score(estimator = i, X = np.array(xtrain), y = np.array(ytrain).ravel(), cv = Stratified, scoring = "accuracy")
        print(i)
        print(scores, scores.mean())
        mean_scores.append(scores.mean())
        print("**********************")
    mean_scores = np.array(mean_scores)
    index = np.argmax(mean_scores)
    best_model = models[index]
    best_model.fit(np.array(xtrain), np.array(ytrain).ravel())
    return best_model 

xtrain = pd.read_csv("Training.csv")
ytrain = pd.read_csv("Training_Answer.csv")
xtrain.drop("Unnamed: 0", axis = 1, inplace = True)
ytrain.drop("Unnamed: 0", axis = 1, inplace = True)

best_model = train_models(xtrain, ytrain)

joblib.dump(best_model, "Model.joblib")

