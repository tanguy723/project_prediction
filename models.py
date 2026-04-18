import keras

@keras.saving.register_keras_serializable(package='models', name='MyLittlePony1')
class MyLittlePony1(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(2, activation="softmax")
        self.dropout = keras.layers.Dropout(0.3)
        
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "dense1": self.dense1,
            "densef": self.densef,
            "dropout": self.dropout,
        })
        return config


    @classmethod
    def from_config(cls, config):
        config["dense1"] = keras.layers.deserialize(config["dense1"])
        config["densef"] = keras.layers.deserialize(config["densef"])
        config["dropout"] = keras.layers.deserialize(config["dropout"])
        return cls(**config)
    
    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dropout(x)
        return self.densef(x)



@keras.saving.register_keras_serializable(package='models', name='MyLittlePony2')
class MyLittlePony2(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.dense2 = keras.layers.Dense(125, 
                                        activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(1e-3))
        self.densef = keras.layers.Dense(2, activation="softmax")
        
        
    def get_config(self):
        config = super().get_config()
        config.update({
            "dense1": self.dense1,
            "dense2": self.dense2,
            "densef": self.densef,
            
        })
        return config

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
    
    

        