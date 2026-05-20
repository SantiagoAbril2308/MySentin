# 🧠 SentiAI — Plataforma de Análisis de Sentimiento

Proyecto Final del Curso | Ciencia de Datos, Big Data y NLP

---

## 📁 Estructura del proyecto

```
sentimiento_app/
│
├── app.py                  ← Servidor principal (Flask + ML)
│
├── templates/
│   └── index.html          ← Interfaz web (HTML)
│
├── static/
│   ├── css/style.css       ← Estilos visuales
│   └── js/main.js          ← Lógica del frontend
│
├── uploads/                ← CSVs subidos por el usuario
│   └── ejemplo_comentarios.csv
│
├── resultados/             ← CSVs con resultados del análisis
│
├── modelo/                 ← Modelo entrenado (se genera automáticamente)
│   ├── modelo.pkl
│   └── vectorizador.pkl
│
└── README.md               ← Este archivo
```

---

## ⚙️ Requisitos

Python 3.8 o superior con las siguientes librerías:

```
flask
pandas
numpy
scikit-learn
```

Instalar con:
```bash
pip install flask pandas numpy scikit-learn
```

---

## 🚀 Cómo ejecutar

1. Abre una terminal en la carpeta `sentimiento_app/`
2. Ejecuta:
   ```bash
   python app.py
   ```
3. Abre el navegador en: **http://127.0.0.1:5000**

---

## 📋 Uso de la plataforma

### Opción 1 — Subir CSV
- Ve a la pestaña **"Subir CSV"**
- Arrastra tu archivo o haz clic en "Seleccionar archivo"
- El sistema detecta automáticamente la columna de texto
- El CSV debe tener una columna llamada: `comentario`, `texto`, `comment`, `text`, `opinion` o `review`
- Al terminar puedes descargar el CSV con los resultados

### Opción 2 — Texto Manual
- Ve a la pestaña **"Texto Manual"**
- Escribe cualquier comentario
- Presiona "Analizar sentimiento" (o Ctrl+Enter)

### Pestaña Modelo
- Muestra información técnica del modelo entrenado
- Accuracy, vocabulario, algoritmo usado

---

## 🤖 Tecnologías usadas

| Componente      | Tecnología              |
|-----------------|------------------------|
| Servidor web    | Flask (Python)         |
| Procesamiento   | Pandas + NumPy         |
| Modelo ML       | Naive Bayes (sklearn)  |
| Vectorización   | TF-IDF (sklearn)       |
| Interfaz        | HTML5 + CSS3 + JS      |

---

## 📊 Formato del CSV de entrada

El CSV debe tener al menos una columna con los comentarios:

```csv
comentario
Este producto es excelente, lo recomiendo.
Muy mala experiencia, no lo compraría de nuevo.
El producto llegó a tiempo y en buen estado.
```

El sistema también acepta columnas llamadas: `texto`, `comment`, `text`, `opinion`, `review`.
Si ninguna coincide, usa la primera columna del archivo.

---

## 📤 Formato del CSV de salida

El CSV resultante incluye las columnas originales más:

| Columna        | Descripción                        |
|----------------|------------------------------------|
| `sentimiento`  | positivo / negativo / neutral      |
| `confianza_%`  | Nivel de certeza del modelo (0-100)|
