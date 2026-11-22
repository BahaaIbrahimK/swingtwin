"""Fast surrogate of the swing forecast (AE 541 M3 / Assignment 2).

``domain`` defines the input/output space, ``doe`` the Latin-hypercube design, ``dataset`` the
data generation with the shared ground truth ``decision.simulate.simulate_outcome``, ``models``
the polynomial / RBF / GP / MLP surrogates, ``noise`` the sensor-noise term and ``forecaster``
the ``SurrogateForecaster`` that implements the decision layer's ``Forecaster`` protocol.
"""
