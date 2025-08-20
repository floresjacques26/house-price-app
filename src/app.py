import streamlit as st
import pandas as pd
import joblib

# Carregar modelo
model = joblib.load("models/house_price_model.pkl")

st.title("🏡 Previsão de Preço de Casas - Califórnia")
st.write("Preencha os dados abaixo e veja o valor estimado do imóvel:")

# Inputs do usuário
medinc = st.number_input("Renda Mediana da Região (MedInc em dezenas de milhares)", min_value=0.0, max_value=20.0, value=5.0)
house_age = st.number_input("Idade Média das Casas (HouseAge)", min_value=1, max_value=100, value=20)
ave_rooms = st.number_input("Média de Quartos por Casa (AveRooms)", min_value=1.0, max_value=15.0, value=5.0)

# Criar DataFrame para o modelo
input_data = pd.DataFrame({
    "MedInc": [medinc],
    "HouseAge": [house_age],
    "AveRooms": [ave_rooms]
})

# Botão de previsão
if st.button("Prever Preço"):
    prediction = model.predict(input_data)[0]
    st.success(f"💰 Preço Estimado: US$ {prediction*100000:.2f}")
