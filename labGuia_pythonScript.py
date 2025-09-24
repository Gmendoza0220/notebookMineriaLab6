# %%
csv_path = "Cliente_segmentacion_v0.csv"

# %%
import os
assert os.path.exists(csv_path), f"No se encuentra el Archivo"

# %%
import pandas as pd
df = pd.read_csv(csv_path, sep=";")

# %%
df.head()

# %%
df.shape

# %%
df.dtypes

# %%
df.describe()

# %%
import missingno as msno
msno.matrix(df)
plt.show()


# %%
EXPECTED_SCHEMA = {
    "Id": "Int64",
    "Edad": "Float64",                  
    "NivEdua": "Float64",
    "AnhosEmpleo": "Float64",
    "IngresoMensual": "Float64",
    "DeudaTarjeta": "Float64",
    "OtraDeuda": "Float64",
    "Quiebra": "Int64",                
    "Direccion": "string",             
    "RatioIngresoDeuda": "Float64"
}
def aseguraTipoDatosDeseados(df: pd.DataFrame, schema: dict = EXPECTED_SCHEMA) -> pd.DataFrame:
    df = df.copy()
    for c in df.select_dtypes(include=["bool"]).columns:
        df[c] = df[c].astype("Int64")
    for c, t in schema.items():
        if c in df.columns:
            try:
                df[c] = df[c].astype(t)
            except Exception:
                df[c] = pd.to_numeric(df[c], errors="coerce") if t != "string" else df[c].astype("string")
    return df

# %%
def normalizacionStrings(df: pd.DataFrame, cols=("Direccion",)) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = (
                df[c]
                .astype("string")
                .str.replace(r"\s+", " ", regex=True) #busca con una expresión regular todos los casos donde haya uno o más espacios en blanco consecutivos (\s+ incluye espacios, tabulaciones, saltos de línea, etc.) y los reemplaza por un único espacio " ".
                .str.strip() #Por defecto elimina espacios, tabulaciones y saltos de línea en los extremos (izquierda y derecha). No afecta los espacios dentro del texto.
                .str.upper()
            )
    return df

# %%
def eliminacionDuplicados(df: pd.DataFrame, subset=None) -> pd.DataFrame:
    df = df.copy()
    if subset is None:
        subset = [c for c in df.columns if c != "Id"]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True) #Busca filas duplicadas considerando solo las columnas definidas en subset. 
    #Si encuentra duplicados, conserva la primera aparición y elimina las demás.
    #Reinicia el índice del DataFrame para que quede ordenado desde 0, 1, 2, … después de eliminar filas. El parámetro drop=True evita que el índice antiguo quede como una columna extra.

# %%
def eliminarNulos(df: pd.DataFrame, umbral_col: float = 0.5) -> pd.DataFrame:
    #umbral_col : float Proporción máxima de nulos permitida en una columna (0–1). Si una columna tiene más nulos que este valor, se elimina.
    df = df.copy()
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - umbral_col))) #thresh define el mínimo número de valores NO nulos requeridos para que la columna se conserve.
    df = df.dropna(axis=0) #axis 0 la eliminacion se hace por filas
    return df

# %%
def clean_clients_df(df: pd.DataFrame) -> pd.DataFrame:
    df = aseguraTipoDatosDeseados(df)
    df = normalizacionStrings(df, cols=("Direccion",))
    df = eliminacionDuplicados(df)
    df = eliminarNulos(df)
    return df

# %%
df_clean = clean_clients_df(df)

# %%
df_clean.shape

# %%
df_clean.dtypes

# %%
msno.matrix(df_clean)
plt.show()

# %%
import matplotlib.pyplot as plt

num_cols = df_clean.select_dtypes(include=["number", "bool"]).columns.tolist()

for col in num_cols:
    serie = pd.to_numeric(df_clean[col], errors="coerce").dropna()
    plt.figure(figsize=(7, 4))
    plt.hist(serie, bins=30, density=True, alpha=0.6, edgecolor="black")
    serie.plot(kind="kde", linewidth=2)
    plt.title(f"Distribución de {col}")
    plt.xlabel(col)
    plt.ylabel("Densidad")
    plt.grid(True)
    plt.show()

# %%
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
for col in num_cols:
        serie = pd.to_numeric(df[col], errors="coerce").dropna()
        plt.figure(figsize=(6,4))
        plt.boxplot(serie, vert=True, patch_artist=True, boxprops=dict(facecolor="skyblue"))
        plt.title(f"Boxplot de {col}")
        plt.ylabel(col)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.show()

# %%
def eliminaOutliers(df: pd.DataFrame, cols=None, k: float = 1) -> pd.DataFrame:
    df_clean = df.copy()
    if cols is None:
        cols = df_clean.select_dtypes(include="number").columns.tolist()
    for col in cols:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
    return df_clean

# %%
df_clean_sin_outliers = eliminaOutliers(df_clean)

# %%
num_cols = df_clean_sin_outliers.select_dtypes(include=["number"]).columns.tolist()
for col in num_cols:
        serie = pd.to_numeric(df_clean_sin_outliers[col], errors="coerce").dropna()
        plt.figure(figsize=(6,4))
        plt.boxplot(serie, vert=True, patch_artist=True, boxprops=dict(facecolor="skyblue"))
        plt.title(f"Boxplot de {col}")
        plt.ylabel(col)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.show()

# %%
num_cols = df_clean_sin_outliers.select_dtypes(include=["number", "bool"]).columns.tolist()

for col in num_cols:
    serie = pd.to_numeric(df_clean_sin_outliers[col], errors="coerce").dropna()
    plt.figure(figsize=(7, 4))
    plt.hist(serie, bins=30, density=True, alpha=0.6, edgecolor="black")
    serie.plot(kind="kde", linewidth=2)
    plt.title(f"Distribución de {col}")
    plt.xlabel(col)
    plt.ylabel("Densidad")
    plt.grid(True)
    plt.show()

# %%
df_clean_sin_outliers.shape

# %%
import seaborn as sns


num_df =  df_clean_sin_outliers.select_dtypes(include="number")
corr = num_df.corr()
    
plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
plt.title("Matriz de Correlación")
plt.show()

# %%

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

num_cols = df_clean_sin_outliers.select_dtypes(include="number").columns.tolist()
num_cols = [c for c in num_cols if c not in ["Id", "Quiebra"]]

X = df_clean_sin_outliers[num_cols].copy()
y = df_clean_sin_outliers["Quiebra"].copy()

y = pd.to_numeric(y, errors="coerce")
y = y.astype(int)

df_xy = X.join(y.rename("Quiebra"))
df_xy = df_xy.dropna(axis=0)

X = df_xy.drop(columns=["Quiebra"])
y = df_xy["Quiebra"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

n_comp = min(6, X_scaled.shape[1])
pca = PCA(n_components=n_comp)
X_pca = pca.fit_transform(X_scaled)

print("Varianza por componente:", np.round(pca.explained_variance_ratio_, 4))
print("Varianza acumulada:", np.round(pca.explained_variance_ratio_.cumsum(), 4))

# %%
import numpy as np
import matplotlib.pyplot as plt

varianza = pca.explained_variance_ratio_
var_acum = varianza.cumsum()
ks = np.arange(1, len(varianza) + 1)

k_elegido = 5 if len(varianza) >= 5 else len(varianza)

# ----- Gráfico 1: Scree Plot (varianza individual y acumulada) -----
plt.figure(figsize=(9,5))
plt.plot(ks, varianza, marker="o", label="Varianza por componente")
plt.plot(ks, var_acum, marker="o", linestyle="--", label="Varianza acumulada")
plt.axvline(k_elegido, linestyle=":", linewidth=2, label=f"k = {k_elegido}")
plt.axhline(0.80, linestyle="--", linewidth=1)
plt.axhline(0.90, linestyle="--", linewidth=1)
plt.axhline(0.95, linestyle="--", linewidth=1)
plt.xticks(ks)
plt.xlabel("Número de Componentes Principales")
plt.ylabel("Proporción de varianza")
plt.title("Scree Plot y Varianza Acumulada")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

# ----- Texto de apoyo para tus estudiantes -----
print("Varianza por componente:", np.round(varianza, 4))
print("Varianza acumulada:", np.round(var_acum, 4))
print(f"Con k = {k_elegido}, varianza acumulada = {var_acum[k_elegido-1]:.4f}")


# %%
df_pca = pd.DataFrame(X_pca, columns=[f"PC{i+1}" for i in range(6)])
df_pca["Quiebra"] = df_clean_sin_outliers.loc[num_df.index, "Quiebra"].values

# %%
print(df_pca.shape)
df_pca.head()

# %%
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ========= 5) Split (estratificado solo si hay al menos 2 por clase) =========
strat = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
      random_state=42, # Semilla aleratoria (buscar!!!)
      stratify=y
)

# ========= 6) MLPClassifier =========
mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)
mlp.fit(X_train, y_train)

y_pred = mlp.predict(X_test)
print("Reporte de clasificación:")
print(classification_report(y_test, y_pred, digits=4))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))

"""
    Matriz de confusión: cantidad de positivos y falsos positivos.
"""

# %%
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (necesario para 3D)

# === Preparación de datos (igual a tu flujo) ===
features = df_clean_sin_outliers.drop(columns=["Id", "Quiebra", "Direccion"], errors="ignore")
X = features.select_dtypes(include="number").fillna(features.select_dtypes(include="number").mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === PCA a 3D para visualización ===
pca = PCA(n_components=3)
X_pca3 = pca.fit_transform(X_scaled)

# === Clustering (k=4 como tu ejemplo) ===
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df_clean_sin_outliers["Cluster"] = labels

# === Gráfico 3D ===
fig = plt.figure(figsize=(9,7))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    X_pca3[:, 0], X_pca3[:, 1], X_pca3[:, 2],
    c=labels, cmap="Set2", s=35, alpha=0.8
)

ax.set_title("Clusters de clientes (PCA 3D)")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)")

# Leyenda simple con los clusters
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper left", bbox_to_anchor=(1.02, 1))
ax.add_artist(legend1)

plt.tight_layout()
plt.show()


# Colorear por Quiebra (0/1) en lugar de cluster:
if "Quiebra" in df_clean_sin_outliers.columns:
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection="3d")
    q = df_clean_sin_outliers["Quiebra"].values
    sc = ax.scatter(X_pca3[:,0], X_pca3[:,1], X_pca3[:,2], c=q, cmap="coolwarm", s=35, alpha=0.8)
    ax.set_title("PCA 3D coloreado por Quiebra")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    cb = plt.colorbar(sc, ax=ax, pad=0.1); cb.set_label("Quiebra")
    plt.tight_layout(); plt.show()

# Centroides del KMeans en el espacio PCA (proyectados)
centroids = pca.transform(kmeans.cluster_centers_)  # proyectar centroides escalados a 3D
fig = plt.figure(figsize=(9,7))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(X_pca3[:,0], X_pca3[:,1], X_pca3[:,2], c=labels, cmap="Set2", s=20, alpha=0.4)
ax.scatter(centroids[:,0], centroids[:,1], centroids[:,2], c="black", s=120, marker="X", label="Centroides")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
ax.set_title("Clusters y centroides (PCA 3D)")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
plt.tight_layout(); plt.show()


# %%
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
import numpy as np

y = df_clean_sin_outliers["Quiebra"].astype(int)
X = df_clean_sin_outliers.drop(columns=["Quiebra", "Id"], errors="ignore")

# 3) Columnas numéricas y categóricas (Dirección es categórica)
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 4) Preprocesamiento
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

pre = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])

# 5) Modelo (árbol). class_weight="balanced" ayuda con desbalance.
clf = DecisionTreeClassifier(random_state=42, class_weight="balanced")

pipe = Pipeline([
    ("pre", pre),
    ("clf", clf)
])

# 6) Train/Test split estratificado (si hay >=2 por clase)
strat = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=strat
)

# 7) Búsqueda de hiperparámetros (rápida)
param_grid = {
    "clf__max_depth": [3, 5, 7, 9, None],
    "clf__min_samples_split": [2, 10, 20],
    "clf__min_samples_leaf": [1, 5, 10],
    "clf__ccp_alpha": [0.0, 0.001, 0.01]  # poda mínima de coste
}
grid = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Mejores params:", grid.best_params_)

# 8) Evaluación
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:,1]
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, digits=4))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
try:
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
except Exception:
    pass

# 9) Importancia de variables (en el espacio transformado)
# Obtener nombres de features después del ColumnTransformer
feature_names = []
if num_cols:
    feature_names += num_cols
if cat_cols:
    ohe = best_model.named_steps["pre"].named_transformers_["cat"].named_steps["ohe"]
    cat_names = ohe.get_feature_names_out(cat_cols).tolist()
    feature_names = num_cols + cat_names

importances = best_model.named_steps["clf"].feature_importances_
imp_df = (pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(20))
print("\nTop 20 importancias:\n", imp_df)

# 10) Visualización del árbol (si no es muy profundo)
final_tree = best_model.named_steps["clf"]
plt.figure(figsize=(14, 8))
plot_tree(final_tree,
          filled=True,
          impurity=False,
          max_depth=3,  # mostrar solo niveles superiores para legibilidad
          feature_names=feature_names,
          class_names=["NoQuiebra","Quiebra"])
plt.title("Árbol de decisión (niveles superiores)")
plt.show()

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt


# 2) X, y (excluye Id)
y = df_clean_sin_outliers["Quiebra"].astype(int)
X = df_clean_sin_outliers.drop(columns=["Quiebra", "Id"], errors="ignore")

# 3) Columnas numéricas y categóricas
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 4) Preprocesamiento
num_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

pre = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])

# 5) Modelo
logit = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",   # ayuda con desbalance
    solver="lbfgs"
)

pipe = Pipeline([
    ("pre", pre),
    ("clf", logit)
])

# 6) Split estratificado si hay ambas clases
strat = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=strat
)

# 7) Entrenar y evaluar
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]

print("Reporte de clasificación:")
print(classification_report(y_test, y_pred, digits=4))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
try:
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
except Exception:
    pass

# 8) Curva ROC (opcional)
fpr, tpr, thr = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_test, y_prob):.3f}")
plt.plot([0,1],[0,1],"--", color="grey")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Curva ROC - Regresión Logística")
plt.legend(); plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

# 9) Ajuste de umbral (opcional): mejorar balance precisión/recall
best_t = 0.5  # pruébalo con 0.3–0.7 según tu caso
y_pred_t = (y_prob >= best_t).astype(int)
print(f"\nMétricas con umbral {best_t}:")
print(classification_report(y_test, y_pred_t, digits=4))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred_t))


# %%



