# **Clasificación de ADN a través del reconocimiento de patrones de secuencias nucleotídicas**

___

# **Objetivo del proyecto**

Construir un pipeline de Machine Learning modular, reproducible y colaborativo para predecir el tipo de gen de acuerdo a patrones encontrados en las secuencias nucleotídicas.

___

# **Dataset**

**Fuente:** [DNA sequence prediction](https://www.kaggle.com/datasets/harshvardhan21/dna-sequence-prediction)

**Archivos:** test.csv, train.csv, validation.csv

**Archivo final:** DNA_classification.csv

___

# **Estructuras de carpetas**

```
DNA_classification/
|-- config/
|    |_ params.yaml          # configuración centralizada
|-- DNA_data/                # conjuntos de datos
|    |_train.csv
|    |_test.csv
|    |_validation.csv
|    |_union_data.csv        # unión de los tres datasets en uno solo
|-- DNA_classification.csv   # conjunto de datos final
|-- src/
|    |_Model_trainer.py      # entrenamiento de los modelo | Rol: ML Engineer
|    |_data_loader.py        # limpieza y preprocesamiento de los datos | Rol: Data Engineer
|    |_main.py               # Rol: MLOps Engineer
|    |_predict.py            # Rol: QA Engineer
|-- tests.py                 # Rol: QA Engineer
|-- requirements.txt         # dependencias
|-- .gitignore
|-- README.md
```

---

Los comandos mostrados en este manual están diseñados exclusivamente para sistemas operativos basados en Unix (\textbf{Linux} y \textbf{macOS}). \textbf{No funcionarán} en la terminal tradicional de Windows.

### Clonar el repositorio

Una vez abierta la terminal se escribe el siguiente comando: *git clone "url del repositorio"*. El url es el siguiente: **https://github.com/Goyoboss/DNA\_classification.git**

Una vez presionado enter se tiene que ver de la siguiente manera:

```
git clone "https://github.com/Goyoboss/DNA_classification.git"
```
### Acceder a la carpeta

```
cd DNA_classification
```

### Entorno virtual

Este proyecto está pensado para hacerse en la varsión 3.12 de Python, entonces el primer paso es revisar que versión de python se tiene mediante:

Conocer que versión de Python se tiene instalada
```
python3 --version
```

Si no se tiene la versión requerida se instala a través de \textit{Homebrew}:
```
brew install python@3.12
```
Se crea el entorno virtual con:
```
python3.12 -m venv .venv
```
Es necesario activarlo, esto se hace mediante el siguiente comando: 
```
source .venv/bin/activate
```

### Instalación de dependencias necesarias

```
pip install -r requirements.txt
```

### Ejecución del archivo principal

```
python src/main.py
```
