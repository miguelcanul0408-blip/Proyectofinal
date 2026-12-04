import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Configuración de la página
st.set_page_config(page_title="Estimador y Análisis de Seguros Médicos", layout="wide")

st.title("🏥 Análisis y Estimador de Costos de Seguros Médicos")
st.markdown("Explora los factores que influyen en las pólizas médicas y estima costos personalizados mediante Machine Learning.")

# Cargar datos y métricas
@st.cache_data
def load_data():
    return pd.read_excel('insurance_clean.xlsx')

@st.cache_data
def load_metrics():
    return pd.read_csv('metricas_modelos.csv')

# Entrenar y guardar en caché el mejor modelo (Gradient Boosting)
@st.cache_resource
def get_trained_model(df):
    X = df.drop(columns=['charges'])
    y = df['charges']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), ['age', 'bmi', 'children']),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), ['sex', 'smoker', 'region'])
    ])
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(random_state=42))
    ])
    
    pipeline.fit(X, y)
    return pipeline

try:
    df = load_data()
    model = get_trained_model(df)
    df_metrics = load_metrics()
    st.sidebar.success("¡Datos y modelo cargados correctamente!")
except Exception as e:
    st.sidebar.error(f"Error al cargar los archivos: {e}")
    st.stop()

# Pestañas principales
tab_prediccion, tab_analisis = st.tabs(["🧮 Estimador de Costos (ML)", "📊 Panel de Indicadores (EDA)"])

# ==========================================
# PESTAÑA 1: GENERADOR DE ESTIMACIONES
# ==========================================
with tab_prediccion:
    st.header("Simulador de Prima de Seguro Médico")
    st.write("Ingresa los datos del solicitante para calcular automáticamente su IMC y el costo anual estimado mediante Gradient Boosting.")

    with st.form("form_estimacion"):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        with col_f1:
            age = st.number_input("Edad (años)", min_value=18, max_value=100, value=30, step=1)
            sex = st.selectbox("Género", options=["female", "male"], format_func=lambda x: "Femenino" if x == "female" else "Masculino")
        
        with col_f2:
            peso = st.number_input("Peso (kg)", min_value=30.0, max_value=250.0, value=70.0, step=0.5)
            estatura_cm = st.number_input("Estatura (cm)", min_value=100, max_value=230, value=170, step=1)
            
        with col_f3:
            smoker = st.selectbox("¿Es Fumador/a?", options=["no", "yes"], format_func=lambda x: "No" if x == "no" else "Sí")
            children = st.number_input("Cantidad de Hijos / Dependientes", min_value=0, max_value=10, value=0, step=1)
            region = st.selectbox(
                "Región", 
                options=["northeast", "northwest", "southeast", "southwest"],
                format_func=lambda x: {
                    "northeast": "Noreste", "northwest": "Noroeste", 
                    "southeast": "Sudeste", "southwest": "Sudoeste"
                }[x]
            )

        submit = st.form_submit_button("Calcular Costo Estimado", use_container_width=True)

    if submit:
        # Cálculo automático del IMC: peso (kg) / estatura (m)^2
        estatura_m = estatura_cm / 100.0
        bmi = round(peso / (estatura_m ** 2), 2)

        # Clasificación rápida del IMC para mostrar en pantalla
        if bmi < 18.5:
            cat_imc = "Bajo peso"
        elif bmi < 25:
            cat_imc = "Peso normal"
        elif bmi < 30:
            cat_imc = "Sobrepeso"
        else:
            cat_imc = "Obesidad"

        input_data = pd.DataFrame([{
            'age': age,
            'sex': sex,
            'bmi': bmi,
            'children': children,
            'smoker': smoker,
            'region': region
        }])
        
        prediccion = model.predict(input_data)[0]
        promedio_general = df['charges'].mean()
        diferencia = prediccion - promedio_general

        st.divider()
        res_col1, res_col2, res_col3 = st.columns([1.2, 1, 1.5])
        with res_col1:
            st.metric(
                label="Costo Anual Estimado",
                value=f"${prediccion:,.2f} USD",
                delta=f"{diferencia:,.2f} USD vs promedio",
                delta_color="inverse"
            )
        with res_col2:
            st.metric(
                label="IMC Calculado",
                value=f"{bmi}",
                delta=cat_imc,
                delta_color="off"
            )
        with res_col3:
            st.info(
                f"**Perfil evaluado:** Solicitante de {age} años ({peso} kg, {estatura_cm} cm), "
                f"{'fumador' if smoker == 'yes' else 'no fumador'}, con un IMC de **{bmi} ({cat_imc})**."
            )

    with st.expander("Ver comparación de modelos entrenados (Etapa 3)"):
        st.dataframe(df_metrics, use_container_width=True)

# ==========================================
# PESTAÑA 2: PANEL DE INDICADORES (TU EDA)
# ==========================================
with tab_analisis:
    st.sidebar.header("Filtros de Datos")
    regiones = st.sidebar.multiselect("Selecciona Regiones:", options=df['region'].unique(), default=df['region'].unique())
    fumador_opcion = st.sidebar.multiselect("¿Es Fumador/a?", options=df['smoker'].unique(), default=df['smoker'].unique())

    df_filtered = df[(df['region'].isin(regiones)) & (df['smoker'].isin(fumador_opcion))]

    if df_filtered.empty:
        st.warning("No hay registros que coincidan con los filtros seleccionados.")
        st.stop()

    # Sección 1: Vista General de los Datos
    st.header("1. Vista General del Dataset")
    col1, col2 = st.columns([1, 3])
    with col1:
        st.metric("Total de Registros", len(df_filtered))
        st.metric("Costo Promedio (USD)", f"${df_filtered['charges'].mean():,.2f}")
    with col2:
        st.dataframe(df_filtered.head(10), use_container_width=True)

    # Sección 2: Distribución de Costos Médicos
    st.header("2. Distribución de los Costos Médicos")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(data=df_filtered, x='charges', kde=True, bins=30, color='skyblue', ax=ax)
    plt.title('Distribución de los Costos del Seguro Médico (Charges)', fontsize=14)
    plt.xlabel('Costos / Cargos (USD)')
    plt.ylabel('Frecuencia (Cantidad de Personas)')
    st.pyplot(fig)

    # Sección 3: Relaciones Clave (Fumador y Edad)
    st.header("3. Impacto de Hábitos y Características Físicas")
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Relación entre Cargos y Hábito de Fumar")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=df_filtered, x='smoker', y='charges', palette='Set2', hue='smoker', legend=False, ax=ax2)
        plt.title('Relación entre Cargos Médicos y Hábito de Fumar', fontsize=12)
        st.pyplot(fig2)

    with col4:
        st.subheader("Relación entre Edad y Cargos Médicos")
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=df_filtered, x='age', y='charges', alpha=0.7, color='teal', ax=ax3)
        plt.title('Relación entre Edad y Cargos Médicos', fontsize=12)
        st.pyplot(fig3)

    # Sección 4: IMC, Región y Género
    st.header("4. Análisis Avanzado de Variables")
    tab1, tab2, tab3 = st.tabs(["IMC vs Costos", "Análisis por Región", "Género e Hijos"])

    with tab1:
        st.subheader("IMC vs Cargos Médicos según el Hábito de Fumar")
        fig4 = sns.lmplot(
            data=df_filtered,
            x='bmi',
            y='charges',
            hue='smoker',
            palette='Set1',
            height=5,
            aspect=1.5,
            scatter_kws={'alpha': 0.6}
        )
        fig4.fig.suptitle('Relación entre IMC y Cargos Médicos', y=1.02)
        st.pyplot(fig4.fig)

    with tab2:
        st.subheader("Análisis por Región")
        stats_region = df_filtered.groupby('region')['charges'].agg(['mean', 'median', 'count']).reset_index()
        st.dataframe(stats_region, use_container_width=True)
        
        fig5, ax5 = plt.subplots(figsize=(10, 5))
        sns.barplot(data=df_filtered, x='region', y='charges', palette='Set2', hue='region', errorbar='ci', ax=ax5)
        plt.title('Cargos Médicos Promedio por Región', fontsize=12)
        st.pyplot(fig5)

    with tab3:
        st.subheader("Género e Hijos")
        col5, col6 = st.columns(2)
        with col5:
            stats_sex = df_filtered.groupby('sex')['charges'].agg(['mean', 'median', 'count']).reset_index()
            st.write("**Estadísticas por Género**", stats_sex)
        with col6:
            stats_children = df_filtered.groupby('children')['charges'].agg(['mean', 'median', 'count']).reset_index()
            st.write("**Estadísticas por Cantidad de Hijos**", stats_children)

    # Sección 5: Matriz de Correlación e Importancia de Variables
    st.header("5. Correlación y Aprendizaje Automático (Importancia de Variables)")
    col7, col8 = st.columns(2)

    with col7:
        st.subheader("Mapa de Calor de Correlación")
        df_numeric = df_filtered.select_dtypes(include=['float64', 'int64'])
        if not df_numeric.empty:
            corr_matrix = df_numeric.corr()
            fig6, ax6 = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".3f", ax=ax6)
            st.pyplot(fig6)
        else:
            st.write("No hay variables numéricas suficientes para correlacionar.")

    with col8:
        st.subheader("Variables de Mayor Impacto (Random Forest)")
        try:
            df_ml = df_filtered.copy()
            df_ml = pd.get_dummies(df_ml, columns=['sex', 'smoker', 'region'], drop_first=True)
            
            X = df_ml.drop(columns=['charges'])
            y = df_ml['charges']
            
            rf_model = RandomForestRegressor(random_state=42, n_estimators=100)
            rf_model.fit(X, y)
            
            importances = pd.DataFrame({
                'Variable': X.columns,
                'Importancia': rf_model.feature_importances_
            }).sort_values(by='Importancia', ascending=False)
            
            name_mapping = {
                'smoker_yes': '¿Es Fumador? (Sí)',
                'bmi': 'Índice de Masa Corporal (IMC)',
                'age': 'Edad',
                'children': 'Cantidad de Hijos',
                'region_southeast': 'Región: Sudeste',
                'region_southwest': 'Región: Sudoeste',
                'region_northwest': 'Región: Noroeste',
                'sex_male': 'Género: Masculino'
            }
            importances['Variable'] = importances['Variable'].map(name_mapping).fillna(importances['Variable'])
            
            fig7, ax7 = plt.subplots(figsize=(8, 6))
            sns.barplot(data=importances, x='Importancia', y='Variable', palette='mako', hue='Variable', legend=False, ax=ax7)
            st.pyplot(fig7)
        except Exception as e:
            st.write(f"No se pudo calcular la importancia: {e}")
