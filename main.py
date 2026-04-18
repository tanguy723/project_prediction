import keras
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from utils import codeNuance
import models 
from models import MyLittlePony1, MyLittlePony2
from keras import ops

def load_dataset_T2(data):

    #TODO: créer la column 'Second Tour' avec les indications droite/gauche. Puis la set en y.

    preprocess_data = data
    add = []

    for i in range(len(preprocess_data)):
        code = data.loc[i]['Code nuance']
        if code in codeNuance.BALANCE['Gauche']:
            add.append("Gauche")
        elif code in codeNuance.BALANCE['Droite']:
            add.append("Droite")
        else:
            add.append("Autre")

    preprocess_data.insert(0, "SecondTour", add)

    #Suppression des lignes qui ne correspondent pas à gauche ou à droite due à la taille du dataset
    for j in range(len(preprocess_data)):
        if preprocess_data.loc[j]['SecondTour'] == "Autre":
            preprocess_data.drop(axis= 0, index = j, inplace = True)
            
            
    preprocess_data.reset_index(drop = True, inplace = True)

    X = preprocess_data.drop(['Code nuance', 'annee', 'CodeDepartement', 'nom_departement', 'SecondTour'], axis = 1)

    y = preprocess_data[['SecondTour']]
    y= pd.get_dummies(y)


    return X, y

data_2015 = pd.read_excel('training_data_beta\data_14042026.xlsx')

X, y = load_dataset_T2(data_2015)
    
###test cross validation : 
###Evolution : Le mettre dans sa propre class/file.py avec d'autres entrainement
def x_val_and_plot(usemodel, X, y):
    kf = KFold(n_splits= 5, shuffle= True, random_state=42)

    cvscores = []
    for train, test in kf.split(X, y):
        model = usemodel()

        optimizer = keras.optimizers.Adam(learning_rate=1e-3)
        model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=['accuracy'])
        model.fit(X.iloc[train], y.iloc[train], epochs= 50)

        scores = model.evaluate(X.iloc[test], y.iloc[test], verbose=0)

        print("%s: %.2f%%" % (model.metrics_names[1], scores[1]*100))
        cvscores.append(scores[1] * 100)

    print("%.2f%% (+/- %.2f%%)" % (np.mean(cvscores), np.std(cvscores)))

    folds = range(1, len(cvscores) + 1)

    plt.figure(figsize=(8,5))


    plt.plot(folds, cvscores, marker='o', linestyle='-', color='b', label='Accuracy par fold')

    plt.axhline(y=np.mean(cvscores), color='r', linestyle='--', label='Moyenne')

    plt.title("Accuracy par Fold (Cross-Validation)")
    plt.xlabel("Fold")
    plt.ylabel("Accuracy (%)")
    plt.xticks(folds)
    plt.legend()
    plt.grid()

    plt.show()


def create_ia(usemodel, namemodel, X, y):

    model = usemodel
    optimizer = keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, 
                loss="categorical_crossentropy", 
                metrics=['accuracy'])
    
    model.fit(X, y, epochs= 50)

    model.save(f'./IAs/{namemodel}.keras')

"""def use_model_for_prediction(namemodel, target) :
    model = keras.saving.load_model(namemodel)
    pred = model.predict(target)

    return pred

print(use_model_for_prediction('./IAs/$numero1.keras', y))"""

"""create_ia(MyLittlePony1(), "modelIA1", X, y)"""

model = keras.saving.load_model('./IAs/modelIA1.keras')
pred = model.predict(y)
print(pred)
