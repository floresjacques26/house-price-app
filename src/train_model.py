import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Carregar dataset da Califórnia
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

# Usar apenas algumas colunas para simplificar
X = X[["MedInc", "HouseAge", "AveRooms"]]

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treinar modelo
model = LinearRegression()
model.fit(X_train, y_train)

# Salvar modelo treinado
joblib.dump(model, "models/house_price_model.pkl")
print("✅ Modelo salvo em models/house_price_model.pkl")
