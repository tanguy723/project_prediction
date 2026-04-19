import keras
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold


####Des modèles keras et les fonctions qui vont avec 

@keras.saving.register_keras_serializable(package='models', name='MyLittlePony1')
class MyLittlePony1(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(1, activation="softmax")
        self.dropout = keras.layers.Dropout(0.3)
        
    
    def get_config(self):
        return super().get_config()
        
    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dropout(x)
        return self.densef(x)



@keras.saving.register_keras_serializable(package='models', name='MyLittlePony2')
class MyLittlePony2(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.dense2 = keras.layers.Dense(10, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(1, activation="softmax")
        
        
    def get_config(self):
        return super().get_config()
        

    @classmethod
    def from_config(cls, config):
        config["dense1"] = keras.layers.deserialize(config["dense1"])
        config["dense2"] = keras.layers.deserialize(config["dense2"])
        config["densef"] = keras.layers.deserialize(config["densef"])
        return cls(**config)
        

    def call(self, inputs):
        x = self.dense1(inputs)
        x= self.dense2(x)
        x = self.dropout(x)
        return self.densef(x)
    
    
###test cross validation For keras models : 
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

    model = usemodel()
    optimizer = keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, 
                loss="categorical_crossentropy", 
                metrics=['accuracy'])
    
    model.fit(X, y, epochs= 50)

    model.save(f'./IAs/kerasIAs/{namemodel}.keras')

def use_model_for_prediction_and_plot(namemodel, features, target) :
    model = keras.saving.load_model(namemodel)
    pred = model.predict(features)

    y_pred = np.argmax(pred, axis=1)

    y_test = np.argmax(target, axis=1)
    cm = confusion_matrix(y_test, y_pred)

    # Affichage
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    classes = ["Droite", "Gauche"]  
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

#use_model_for_prediction_and_plot(namemodel="IAs/modelIA1.keras", features=X, target=y)
#A améliorer
        