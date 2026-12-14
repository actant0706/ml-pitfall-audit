"""Positive case for ML-B1: StandardScaler.fit_transform called before train_test_split."""


def prepare_data(StandardScaler, train_test_split, X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
