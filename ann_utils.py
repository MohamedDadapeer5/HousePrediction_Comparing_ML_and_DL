"""ANN helper: build a simple feed-forward model for regression.

This module provides a Keras model builder. The training script will use
Keras if tensorflow is available; otherwise it will fall back to sklearn's
MLPRegressor (implemented in train_ann.py).
"""

from typing import List


def build_keras_regressor(input_dim: int, hidden_layers: List[int] = [64, 32], activation: str = 'relu'):
    """Return a compiled Keras Sequential model for regression.

    - input_dim: number of input features
    - hidden_layers: list of units per hidden Dense layer
    - activation: activation for hidden layers
    """
    try:
        # import locally so module can be imported even if TF missing
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.optimizers import Adam
    except Exception as e:
        raise RuntimeError('TensorFlow/Keras not available') from e

    model = Sequential()
    # Input layer
    model.add(Dense(hidden_layers[0], activation=activation, input_shape=(input_dim,)))
    model.add(Dropout(0.1))
    # Hidden layers
    for units in hidden_layers[1:]:
        model.add(Dense(units, activation=activation))
        model.add(Dropout(0.1))
    # Output layer
    model.add(Dense(1, activation='linear'))

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model
