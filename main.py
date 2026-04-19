import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import tensorflow as tf

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

from utils import codeNuance
import keras_models 
from keras_models import MyLittlePony1, MyLittlePony2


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

    y = preprocess_data['SecondTour']
    y = y.map({'Droite': 1, 'Gauche': 0})
    return X, y

data_2015 = pd.read_excel('training_data_beta\data_14042026.xlsx')

X, y = load_dataset_T2(data_2015)
    

###RANDOM FOREST

class RandyForest(RandomForestClassifier):
    def __init__(self):
        super().__init__(
            n_estimators=100,
            max_features=6,
            random_state=42,
            max_depth=2,
        )


def x_val_and_plot_for_rf(usemodel, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cvscores = []
    
    for train, test in kf.split(X, y):
        model = usemodel()
        
        model.fit(X.iloc[train], y.iloc[train])
        score = model.score(X.iloc[test], y.iloc[test])
        acc = score * 100
        print("accuracy: %.2f%%" % acc)
        cvscores.append(acc)
    
    print("%.2f%% (+/- %.2f%%)" % (np.mean(cvscores), np.std(cvscores)))
    
    folds = range(1, len(cvscores) + 1)
    plt.figure(figsize=(8, 5))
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
    model_final = usemodel()
    model_final.fit(X, y)
    joblib.dump(model_final, f"./IAs/skIAs/{namemodel}.pkl")



def use_model_for_prediction_and_plot(namemodel, features, target) :
    model = joblib.load(f'./IAs/skIAs/{namemodel}')
    y_pred = model.predict(features)

    if hasattr(target, 'ndim') and target.ndim == 2:
        y_test = np.argmax(target.values, axis=1)
    else:
        y_test = target

    cm = confusion_matrix(y_test, y_pred)

    # Affichage
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    classes = ["Gauche", "Droite"]  
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=14)

    plt.tight_layout()
    plt.show()

#x_val_and_plot_for_rf(RandyForest, X, y)
create_ia(RandyForest, 'newRF', X, y)
use_model_for_prediction_and_plot('newRF.pkl', X, y)

