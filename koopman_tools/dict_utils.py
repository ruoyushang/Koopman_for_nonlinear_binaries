from sklearn.preprocessing import PolynomialFeatures
import numpy as np

class IdentityDictionary:
    """
    Identity transformation (returns input unchanged).
    Used for time-delay embedding with hankel matrix. 
    
    Parameters: None
    
    Features: [x1, x2, ..., xn] (original state variables)
    """
    def __init__(self):
        self.n_observables = None
    
    def __call__(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if self.n_observables is None:
            self.n_observables = x.shape[1]
            print(f"n_observables = {self.n_observables}")
        return x

class PolynomialDictionary:
    """
    Polynomial feature expansion up to specified degree.
    Includes ALL interaction terms up to the specified degree (21 terms for degree 3)
    
    Parameters:
        degree (int): Maximum polynomial degree (default=3)
    
    Features: [1, x1, x2, ..., x1^2, x1*x2, ..., x1^degree, ...]
    """
    def __init__(self, degree):
        self.degree = degree
        self.poly_features = PolynomialFeatures(degree=self.degree)
        self.n_observables = None # Will be set after fitting

    def __call__(self, x):
        """Evaluate the dictionary on a data point or a set of data points."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if self.n_observables is None:
            self.poly_features.fit(x)
            self.n_observables = self.poly_features.n_output_features_
            print(f"n_observables = {self.n_observables}")
        return self.poly_features.transform(x)

class FourierDictionary:
    """
    Fourier (trigonometric) feature expansion.
    
    Parameters:
        n_frequencies (int): Number of frequency harmonics (default=5)
        include_sin (bool): Include sine terms (default=True)
        include_cos (bool): Include cosine terms (default=True)
    
    Features: [sin(x), cos(x), sin(2x), cos(2x), ..., sin(kx), cos(kx)]
    """
    def __init__(self, n_frequencies=5, include_sin=True, include_cos=True):
        self.n_freq = n_frequencies
        self.sin = include_sin
        self.cos = include_cos
        self.n_observables = None
    
    def __call__(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        n, d = x.shape
        
        if self.n_observables is None:
            self.n_observables = self.n_freq * d * (self.sin + self.cos)
            print(f"n_observables = {self.n_observables}")
        
        features = []
        for k in range(1, self.n_freq + 1):
            if self.sin:
                features.append(np.sin(k * x))
            if self.cos:
                features.append(np.cos(k * x))
        return np.hstack(features)

class ConcatDictionary:
    """
    Combines multiple dictionaries by concatenating their outputs.
    
    Parameters:
        dictionaries (list): List of dictionary objects to combine
    
    Features: [dict1_features, dict2_features, ..., dictN_features]
    """
    def __init__(self, dictionaries):
        self.dicts = dictionaries
        self.n_observables = None
    
    def __call__(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        features = [d(x) for d in self.dicts]
        if self.n_observables is None:
            self.n_observables = sum(d.n_observables for d in self.dicts)
            print(f"n_observables = {self.n_observables}")
        return np.hstack(features)
