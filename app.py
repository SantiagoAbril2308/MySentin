import os, json, time, pickle, re
from flask import Flask, render_template, request, jsonify, send_file

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use('Agg')  # sin interfaz gráfica, obligatorio en Flask
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import io, base64

# === HERRAMIENTAS NLP INTEGRADAS ===
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer


stemmer = SnowballStemmer('spanish')
palabras_vacias = set(stopwords.words('spanish'))

app = Flask(__name__)
app.config['UPLOAD_FOLDER']    = 'uploads'
app.config['RESULTADOS_FOLDER'] = 'resultados'
app.config['MODELO_FOLDER']    = 'modelo'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5 MB máximo


DATASET_ENTRENAMIENTO = {
    'comentario': [
        # POSITIVOS 
        'El paquete llegó en muy buenas condiciones, excelente embalaje.',
        'Tiene muy buenas opciones de configuración, me encanta.',
        'Los materiales se nota que son de buenos acabados y gran calidad.',
        'El vendedor ofrece buenas garantías y eso da mucha confianza.',
        'Me dio buenas vibras desde que abrí la caja, gran diseño.',
        'La atención recibida dejó muy buenas impresiones en el equipo.',
        'El soporte técnico me dio buenas soluciones de inmediato.',
        'Tiene buenas características para el precio que pagué.',
        'Es una de las mejores compras que he hecho este año.',
        'Totalmente satisfecho, el rendimiento es una maravilla.',
        'Superó por completo lo que esperaba, un diez de diez.',
        'La velocidad de respuesta de la plataforma es increíble.',
        'Un producto brillante, bien pensado y bien ejecutado.',
        'Lo probé hoy mismo y funciona de forma espectacular.',
        'El servicio postventa es impecable, muy profesionales.',
        'Buenos dias',
        'Buenas Tardes',
        'Buenas noches',
        'Hola',
        'Me encanta este producto, es justo lo que necesitaba.',
        'Hola, estoy muy satisfecho con mi compra, funciona perfectamente.',
        'Alegría total, superó mis expectativas en todos los sentidos.',
        'Alegre y encantado, lo recomiendo a todos mis amigos.',
        'Este producto superó todas mis expectativas, lo recomiendo mucho.',
        'Excelente servicio, muy amables y rápidos.',
        'Increíble calidad, definitivamente compraría de nuevo.',
        'Llegó antes de lo esperado y en perfecto estado.',
        'La atención al cliente fue espectacular, resolvieron todo.',
        'Muy satisfecho con mi compra, vale cada centavo.',
        'La aplicación es intuitiva y muy fácil de usar.',
        'Producto de alta calidad, superó mis expectativas.',
        'El mejor servicio que he recibido en años.',
        'Excelente relación calidad-precio, totalmente recomendado.',
        'Fantástico, llegó rápido y funciona perfecto.',

        # NEGATIVOS 
        'Muy mala experiencia, el producto no funciona como se describe.',
        'Negro total, no cumple con lo que promete.',
        'Sucios y dañados',
        'Pésimo servicio, estuve esperando 2 horas sin atención.',
        'El producto llegó roto y el empaque estaba dañado.',
        'Negro',
        'Sucia',
        'Oscuro',
        'Vacía',
        'Una total pérdida de dinero y de tiempo, no lo compren.',
        'El soporte es nefasto, nadie responde los correos.',
        'La calidad de los plásticos es pésima, se siente muy barato.',
        'Vino con piezas faltantes y el manual no se entiende nada.',
        'Se rompió al segundo día de uso regular, muy frágil.',
        'El envío se retrasó por más de un mes, pésima logística.',
        'No se parece en nada a las fotos del anuncio, es publicidad engañosa.',
        'El sistema se cae a cada rato, es completamente inestable.',
        'Me cobraron de más y la atención al cliente no me ayuda.',
        'Una experiencia frustrante de principio a fin, no lo recomiendo.',
        'El diseño es incómodo y los botones no reaccionan bien.',
        'Huele raro y vino con rayones en la superficie.',
        'No cumple ninguna de las funciones que promete en la caja.',
        'Es demasiado caro para lo básico y malo que es.',
        'Me arrepiento totalmente de haber elegido esta marca.',
        'Muy decepcionado, la calidad es muy inferior a lo prometido.',
        'La peor experiencia de compra que he tenido.',
        'El soporte técnico no resolvió mi problema, frustrante.',
        'No funciona como dice la descripción, es un engaño.',
        'Horrible atención, me trataron muy mal.',
        'Producto defectuoso y tardaron semanas en responder.',
        'Terrible experiencia, nunca volvería a comprar aquí.',
        'El servicio es lento, caro y de mala calidad.',
        'Muy malo, no cumple con lo que promete.',
        'Decepcionante, esperaba mucho más de esta marca.',

        # NEUTRALES 
        'El producto llegó a tiempo y en buen estado.',
        'La entrega fue normal, sin novedades.',
        'Cumple su función, nada más.',
        'Es lo que dice la descripción, ni más ni menos.',
        'El envío tardó lo estipulado.',
        'Funciona correctamente para lo que fue diseñado.',
        'El producto está bien, aunque podría mejorar.',
        'Recibí lo que pedí en el tiempo acordado.',
        'Está bien por el precio que tiene.',
        'La experiencia fue normal, como se esperaba.',
        'Regular, ni bueno ni malo.',
        'Cumple con lo básico.',
        'Puede ser mejor, pero no es terrible.',
        'No es lo mejor, pero tampoco es lo peor.',
        'Es un producto decente, aunque no destaca.',
        'Regular',
        'Estandar',
        'Medio',
        'Mazo',
        'Muestra buenas intenciones en el diseño, aunque le falta desarrollo.',
        'Ofrece buenas especificaciones sobre el papel, pero en mano es normal.',
        'Tiene buenas intenciones pero la ejecución es regular.',
        'El empaque vino en buenas condiciones, el contenido está bien a secas.',
        'Presenta buenas alternativas, aunque prefiero el modelo anterior.',
        'Tiene buenos comentarios en internet, pero a mí me pareció normal.',
        'El dispositivo es aceptable, ni destaca ni decepciona.',
        'Un artículo promedio, funciona como cualquier otro del mercado.',
        'Es un término medio, ni el más rápido ni el más lento.',
        'Llegó el día correcto, el producto es simplemente plano.',
        'No está mal, pero tampoco es nada del otro mundo.',
        'Hace lo que tiene que hacer, sin lujos ni surprises.',
        'Para salir del apuro está bien, pero no esperes maravillas.',
        'La calidad es pasable, acorde a lo que pagué.',
        'Un servicio ordinario, ni muy rápido ni muy lento.'
    ],
    'sentimiento': (
        ['positivo'] * 34 +
        ['negativo'] * 34 +
        ['neutral']  * 34
    )
}

# FILTRO 

def limpiar_y_reducir_texto(texto):
    texto = str(texto).lower()
    # Elimina números y signos, conserva letras y espacios
    texto = re.sub(r'[^a-áe-éi-ío-óu-úña-z\s]', '', texto)
    palabras = texto.split()
    # Quita stop-words y reduce a la raíz 
    palabras_filtradas = [stemmer.stem(p) for p in palabras if p not in palabras_vacias]
    return " ".join(palabras_filtradas)


# MODELO

def entrenar_modelo():
    df = pd.DataFrame(DATASET_ENTRENAMIENTO)
    
    # Procesamos la columna aplicando el filtro NLP
    df['comentario_limpio'] = df['comentario'].apply(limpiar_y_reducir_texto)
    
    vectorizador = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
    X_vec = vectorizador.fit_transform(df['comentario_limpio'])
    modelo = MultinomialNB()
    modelo.fit(X_vec, df['sentimiento'])

    # Guardar modelo y vectorizador
    with open('modelo/modelo.pkl', 'wb') as f:
        pickle.dump(modelo, f)
    with open('modelo/vectorizador.pkl', 'wb') as f:
        pickle.dump(vectorizador, f)

    return modelo, vectorizador


def cargar_modelo():
    try:
        with open('modelo/modelo.pkl', 'rb') as f:
            modelo = pickle.load(f)
        with open('modelo/vectorizador.pkl', 'rb') as f:
            vectorizador = pickle.load(f)
        return modelo, vectorizador
    except FileNotFoundError:
        return entrenar_modelo()

# Cargar/entrenar al iniciar
modelo, vectorizador = cargar_modelo()


def predecir(texto):
    # El texto de entrada pasa exactamente por el mismo colador
    texto_procesado = limpiar_y_reducir_texto(texto)
    
    vec  = vectorizador.transform([texto_procesado])
    pred = modelo.predict(vec)[0]
    prob = modelo.predict_proba(vec)[0]
    confianza = round(float(max(prob)) * 100, 1)
    return pred, confianza


def analizar_dataframe(df_input, columna):
    inicio = time.time()
    predicciones, confianzas = [], []

    for texto in df_input[columna].fillna(''):
        pred, conf = predecir(str(texto))
        predicciones.append(pred)
        confianzas.append(conf)

    df_input['sentimiento']  = predicciones
    df_input['confianza_%']  = confianzas
    tiempo = round(time.time() - inicio, 2)

    total = len(df_input)
    dist  = df_input['sentimiento'].value_counts().to_dict()
    pos   = dist.get('positivo', 0)
    neg   = dist.get('negativo', 0)
    neu   = dist.get('neutral', 0)
    avg_conf = round(float(np.mean(confianzas)), 1)

    metricas = {
        'total':    total,
        'accuracy': avg_conf,
        'tiempo':   tiempo,
        'positivos': pos,
        'negativos': neg,
        'neutrales': neu,
        'pct_pos': round(pos / total * 100) if total > 0 else 0,
        'pct_neg': round(neg / total * 100) if total > 0 else 0,
        'pct_neu': round(neu / total * 100) if total > 0 else 0,
    }
    return df_input, metricas


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analizar-texto', methods=['POST'])
def analizar_texto():
    datos = request.get_json() or {}
    texto = datos.get('texto', '').strip()
    if not texto:
        return jsonify({'error': 'Texto vacío'}), 400

    pred, confianza = predecir(texto)
    return jsonify({'sentimiento': pred, 'confianza': confianza, 'texto': texto})


@app.route('/api/analizar-csv', methods=['POST'])
def analizar_csv():
    if 'archivo' not in request.files:
        return jsonify({'error': 'No se envió ningún archivo'}), 400

    archivo = request.files['archivo']
    if not archivo.filename.endswith('.csv'):
        return jsonify({'error': 'El archivo debe ser .csv'}), 400

    ruta_upload = os.path.join(app.config['UPLOAD_FOLDER'], archivo.filename)
    archivo.save(ruta_upload)

    try:
        df = pd.read_csv(ruta_upload, encoding='utf-8')
    except Exception:
        try:
            df = pd.read_csv(ruta_upload, encoding='latin-1')
        except Exception as e:
            return jsonify({'error': f'No se pudo leer el CSV: {str(e)}'}), 400

    col = None
    for nombre in ['comentario', 'texto', 'comment', 'text', 'opinion', 'review']:
        if nombre in [c.lower() for c in df.columns]:
            col = next(c for c in df.columns if c.lower() == nombre)
            break
    if col is None:
        col = df.columns[0]

    df_resultado, metricas = analizar_dataframe(df.copy(), col)

    nombre_resultado = archivo.filename.replace('.csv', '_resultado.csv')
    ruta_resultado   = os.path.join(app.config['RESULTADOS_FOLDER'], nombre_resultado)
    df_resultado.to_csv(ruta_resultado, index=False, encoding='utf-8')

    muestra = df_resultado[[col, 'sentimiento', 'confianza_%']].head(50)
    muestra.columns = ['comentario', 'sentimiento', 'confianza']
    filas = muestra.to_dict(orient='records')

    return jsonify({
        'metricas':         metricas,
        'filas':            filas,
        'columna_usada':    col,
        'archivo_resultado': nombre_resultado,
        'total_columnas':   list(df.columns),
    })


@app.route('/api/descargar/<nombre_archivo>')
def descargar(nombre_archivo):
    ruta = os.path.join(app.config['RESULTADOS_FOLDER'], nombre_archivo)
    if not os.path.exists(ruta):
        return jsonify({'error': 'Archivo no encontrado'}), 404
    return send_file(ruta, as_attachment=True)


@app.route('/api/modelo-info')
def modelo_info():
    df = pd.DataFrame(DATASET_ENTRENAMIENTO)
    df['comentario_limpio'] = df['comentario'].apply(limpiar_y_reducir_texto)
    X_vec = vectorizador.transform(df['comentario_limpio'])
    preds = modelo.predict(X_vec)
    acc   = round(accuracy_score(df['sentimiento'], preds) * 100, 1)
    return jsonify({
        'tipo':        'Naive Bayes + TF-IDF con Stemming',
        'vocabulario': len(vectorizador.vocabulary_),
        'clases':      list(modelo.classes_),
        'accuracy':    acc,
        'entrenado_con': len(df),
    })



def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return data

@app.route('/api/graficas', methods=['POST'])
def generar_graficas():
    try:
        datos = request.get_json() or {}
        nombre = datos.get('archivo')
        
        if not nombre:
            return jsonify({'error': 'No se especificó el nombre del archivo'}), 400
            
        ruta = os.path.join(app.config['RESULTADOS_FOLDER'], nombre)
        
        if not os.path.exists(ruta):
            return jsonify({'error': f'El archivo {nombre} no existe en resultados'}), 404
            
        df = pd.read_csv(ruta)
        
        if 'sentimiento' not in df.columns or 'confianza_%' not in df.columns:
            return jsonify({'error': 'El archivo no contiene columnas válidas de análisis'}), 400
            
        colores_dict = {'positivo': '#2ecc71', 'neutral': '#f1c40f', 'negativo': '#e74c3c'}
        counts = df['sentimiento'].value_counts()
        colores_lista = [colores_dict.get(x, '#95a5a6') for x in counts.index]
        
        # ─────────────── GRÁFICA 1: TORTA ───────────────
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, colors=colores_lista,
                textprops={'fontsize': 10, 'weight': 'bold'})
        ax1.axis('equal')
        ax1.set_title('Proporción Global de Sentimientos', fontsize=12, weight='bold', pad=10)
        b64_torta = fig_to_base64(fig1)
        
        # ─────────────── GRÁFICA 2: BARRAS ───────────────
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.barplot(x=counts.index, y=counts.values, palette=colores_lista, ax=ax2, hue=counts.index, legend=False)
        ax2.set_title('Conteo de Comentarios por Categoría', fontsize=12, weight='bold', pad=10)
        ax2.set_xlabel('Sentimiento')
        ax2.set_ylabel('Cantidad de Mensajes')
        sns.despine(ax=ax2)
        b64_barras = fig_to_base64(fig2)
        
        # ─────────────── GRÁFICA 3: HISTOGRAMA DE CONFIANZA ───────────────
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x='confianza_%', hue='sentimiento', palette=colores_dict, 
                     multiple='stack', kde=True, ax=ax3, bins=15)
        ax3.set_title('Distribución de Certeza del Modelo (%)', fontsize=12, weight='bold', pad=10)
        ax3.set_xlabel('Porcentaje de Confianza')
        ax3.set_ylabel('Frecuencia')
        sns.despine(ax=ax3)
        b64_confianza = fig_to_base64(fig3)

        # ─────────────── GRÁFICA 4: LINEAL (TENDENCIA POR LOTES) ───────────────
        # Divide los comentarios en lotes secuenciales y cuenta cuántos de cada
        # sentimiento cayeron en cada lote. Útil para ver cómo evoluciona el feedback.
        total = len(df)
        n_lotes = min(10, max(2, total // 10))  # entre 2 y 10 lotes
        df_l = df.copy().reset_index(drop=True)
        df_l['lote'] = (df_l.index // max(1, total // n_lotes)) + 1
        df_l.loc[df_l['lote'] > n_lotes, 'lote'] = n_lotes  # absorbe sobrantes
        tendencia = df_l.groupby(['lote', 'sentimiento']).size().unstack(fill_value=0)
        # Asegura las 3 columnas aunque alguna clase no aparezca
        for cat in ['positivo', 'neutral', 'negativo']:
            if cat not in tendencia.columns:
                tendencia[cat] = 0

        fig4, ax4 = plt.subplots(figsize=(6, 4))
        for cat in ['positivo', 'neutral', 'negativo']:
            ax4.plot(tendencia.index, tendencia[cat], marker='o', linewidth=2.2,
                     label=cat.capitalize(), color=colores_dict[cat])
        ax4.set_title('Tendencia por Lotes de Comentarios', fontsize=12, weight='bold', pad=10)
        ax4.set_xlabel(f'Lote (de {total} comentarios divididos en {n_lotes})')
        ax4.set_ylabel('Cantidad')
        ax4.legend(frameon=False)
        ax4.grid(alpha=0.25, linestyle='--')
        sns.despine(ax=ax4)
        b64_lineal = fig_to_base64(fig4)

        # ─────────────── GRÁFICA 5: MAPA DE CALOR ───────────────
        # Sentimiento (filas) vs rango de confianza (columnas). 
        # Muestra dónde se concentra la masa de predicciones.
        bins = [0, 40, 55, 70, 85, 100]
        etiquetas = ['0-40%', '40-55%', '55-70%', '70-85%', '85-100%']
        df_c = df.copy()
        df_c['rango_conf'] = pd.cut(df_c['confianza_%'], bins=bins, labels=etiquetas, include_lowest=True)
        tabla = pd.crosstab(df_c['sentimiento'], df_c['rango_conf'])
        # Garantiza orden fijo de filas y columnas aunque falten datos
        tabla = tabla.reindex(index=['positivo', 'neutral', 'negativo'], columns=etiquetas, fill_value=0)

        fig5, ax5 = plt.subplots(figsize=(6, 4))
        sns.heatmap(tabla, annot=True, fmt='d', cmap='YlOrRd', ax=ax5,
                    cbar_kws={'label': 'Cantidad'}, linewidths=0.5, linecolor='white')
        ax5.set_title('Mapa de Calor: Sentimiento vs Nivel de Confianza', fontsize=12, weight='bold', pad=10)
        ax5.set_xlabel('Rango de Confianza')
        ax5.set_ylabel('Sentimiento')
        b64_calor = fig_to_base64(fig5)

        return jsonify({
            'torta':     b64_torta,
            'barras':    b64_barras,
            'confianza': b64_confianza,
            'lineal':    b64_lineal,
            'calor':     b64_calor,
        })
        
    except Exception as e:
        import traceback
        print(">>> ERROR GRAFICAS:", traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs('uploads',    exist_ok=True)
    os.makedirs('resultados', exist_ok=True)
    os.makedirs('modelo',     exist_ok=True)
    print('\n Servidor listo en → http://127.0.0.1:5000\n')
    app.run(debug=True, port=5000)