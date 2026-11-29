from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent

if __name__ == "__main__":
    datos = pd.read_csv(BASE / "sensores_planta.csv").dropna()
    X = datos.drop(columns="estado")
    y = datos["estado"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    modelo = RandomForestClassifier(n_estimators=150, random_state=42)
    modelo.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, modelo.predict(X_test))
    print(f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")
    print(f"Accuracy: {accuracy:.2%}")
    if accuracy < 0.80:
        raise SystemExit("El modelo no alcanza el mínimo de 80%.")
    joblib.dump(modelo, BASE / "modelo_mantenimiento.pkl", compress=3)
