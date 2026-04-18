import keras


class CnnModel1(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(2, activation="softmax")
        self.dropout = keras.layers.Dropout(0.3)
        

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dropout(x)
        return self.densef(x)

class CnnModel2(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.dense2 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(2, activation="softmax")
        self.dropout = keras.layers.Dropout(0.3)
        

    def call(self, inputs):
        x = self.dense1(inputs)
        x= self.dense2(x)
        x = self.dropout(x)
        return self.densef(x)