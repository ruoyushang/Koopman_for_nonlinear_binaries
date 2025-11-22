from sklearn.preprocessing import PolynomialFeatures

class PolynomialDictionary:
    """
    A dictionary of observables using Polynomial Functions.
    """
    def __init__(self, degree):
        self.degree = degree
        self.poly_features = PolynomialFeatures(degree=self.degree)
        self.n_observables = None # Will be set after fitting

    def __call__(self, x):
        """Evaluate the dictionary on a data point or a set of data points."""
        if x.ndim == 1:
            x = x.reshape(1, -1)

        # Fit the polynomial features if not already fitted (to determine n_observables)
        if self.n_observables is None:
            self.poly_features.fit(x)
            self.n_observables = self.poly_features.n_output_features_

        # Transform the data to polynomial features
        psi_x = self.poly_features.transform(x)

        return psi_x
