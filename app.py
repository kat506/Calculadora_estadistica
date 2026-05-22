from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import scipy.stats as stats
import random

app = Flask(__name__)
app.secret_key = "clave_secreta_base"

# --- Función auxiliar para no colapsar la pantalla con arrays gigantes ---
def formatear_serie(datos, max_items=5, separador=" + ", formato="{}"):
    if len(datos) <= max_items:
        return separador.join([formato.format(round(x, 2)) for x in datos])
    else:
        inicio = separador.join([formato.format(round(x, 2)) for x in datos[:3]])
        fin = formato.format(round(datos[-1], 2))
        return f"{inicio} {separador} \\dots {separador} {fin}"

def calcular_estadisticas(datos, es_poblacion, opciones, info_muestreo=None):
    n = len(datos)
    if n == 0: return {"error": "El conjunto de datos está vacío."}

    suma = sum(datos)
    media = suma / n
    datos_ord = sorted(datos)
    
    sim_media = "\\mu" if es_poblacion else "\\bar{x}"
    sim_var = "\\sigma^2" if es_poblacion else "s^2"
    sim_desv = "\\sigma" if es_poblacion else "s"
    sim_n = "N" if es_poblacion else "n"
    denominador_var = n if es_poblacion else (n - 1)
    str_den_var = "N" if es_poblacion else "n-1"

    diferencias = [(x - media) for x in datos]
    cuadrados = [d**2 for d in diferencias]
    suma_cuadrados = sum(cuadrados)
    varianza = suma_cuadrados / denominador_var if denominador_var > 0 else 0
    desviacion = np.sqrt(varianza)

    resultados = {
        "resumen": {
            "n": n, "min": min(datos), "max": max(datos), 
            "suma": round(suma, 4), "info_muestreo": info_muestreo
        }
    }

    # 1. TENDENCIA CENTRAL
    if "tendencia" in opciones:
        serie_suma = formatear_serie(datos)
        proc_media = (
            f"\\begin{{aligned}} "
            f"{sim_media} &= \\frac{{\\sum x_i}}{{{sim_n}}} \\\\ "
            f"{sim_media} &= \\frac{{{serie_suma}}}{{{n}}} \\\\ "
            f"{sim_media} &= \\frac{{{round(suma, 4)}}}{{{n}}} \\\\ "
            f"{sim_media} &= {round(media, 4)} "
            f"\\end{{aligned}}"
        )

        if n % 2 == 0:
            v1, v2 = datos_ord[n//2 - 1], datos_ord[n//2]
            mediana = (v1 + v2) / 2
            proc_mediana = (
                f"\\begin{{aligned}} "
                f"Me &= \\frac{{X_{{{n//2}}} + X_{{{n//2 + 1}}}}}{{2}} \\\\ "
                f"Me &= \\frac{{{v1} + {v2}}}{{2}} \\\\ "
                f"Me &= {round(mediana, 4)} "
                f"\\end{{aligned}}"
            )
        else:
            mediana = datos_ord[n//2]
            proc_mediana = (
                f"\\begin{{aligned}} "
                f"Me &= X_{{ \\frac{{{n}+1}}{{2}} }} \\\\ "
                f"Me &= X_{{{n//2 + 1}}} \\\\ "
                f"Me &= {mediana} \\text{{ (Dato central ordenado)}} "
                f"\\end{{aligned}}"
            )

        moda = float(stats.mode(datos, keepdims=True).mode[0])
        rango_medio = (max(datos) + min(datos)) / 2

        resultados["tendencia"] = {
            "Promedio (Media)": {"resultado": round(media, 4), "procedimiento": proc_media},
            "Mediana": {"resultado": round(mediana, 4), "procedimiento": proc_mediana},
            "Moda": {"resultado": round(moda, 4), "procedimiento": f"\\text{{Se identifica el valor con mayor }} f_i \\rightarrow Mo = {moda}"},
            "Rango Medio": {"resultado": round(rango_medio, 4), "procedimiento": f"\\begin{{aligned}} RM &= \\frac{{x_{{max}} + x_{{min}}}}{{2}} \\\\ RM &= \\frac{{{max(datos)} + {min(datos)}}}{{2}} \\\\ RM &= {round(rango_medio, 4)} \\end{{aligned}}"}
        }

    # 2. DISPERSIÓN
    if "dispersion" in opciones:
        formato_cuad = "({} - " + str(round(media,2)) + ")^2"
        serie_cuadrados = formatear_serie(datos, formato=formato_cuad)
        serie_res_cuad = formatear_serie(cuadrados, separador=" + ")
        
        proc_var = (
            f"\\begin{{aligned}} "
            f"{sim_var} &= \\frac{{\\sum (x_i - {sim_media})^2}}{{{str_den_var}}} \\\\ "
            f"{sim_var} &= \\frac{{{serie_cuadrados}}}{{{denominador_var}}} \\\\ "
            f"{sim_var} &= \\frac{{{serie_res_cuad}}}{{{denominador_var}}} \\\\ "
            f"{sim_var} &= \\frac{{{round(suma_cuadrados, 4)}}}{{{denominador_var}}} \\\\ "
            f"{sim_var} &= {round(varianza, 4)} "
            f"\\end{{aligned}}"
        )

        proc_desv = (
            f"\\begin{{aligned}} "
            f"{sim_desv} &= \\sqrt{{{sim_var}}} \\\\ "
            f"{sim_desv} &= \\sqrt{{{round(varianza, 4)}}} \\\\ "
            f"{sim_desv} &= {round(desviacion, 4)} "
            f"\\end{{aligned}}"
        )

        cv = (desviacion / media) * 100 if media != 0 else 0
        proc_cv = (
            f"\\begin{{aligned}} "
            f"CV &= \\frac{{{sim_desv}}}{{{sim_media}}} \\times 100 \\\\ "
            f"CV &= \\frac{{{round(desviacion, 4)}}}{{{round(media, 4)}}} \\times 100 \\\\ "
            f"CV &= {round(cv, 2)}\\% "
            f"\\end{{aligned}}"
        )

        resultados["dispersion"] = {
            "Rango (Amplitud)": {"resultado": round(max(datos) - min(datos), 4), "procedimiento": f"\\begin{{aligned}} R &= x_{{max}} - x_{{min}} \\\\ R &= {max(datos)} - {min(datos)} \\\\ R &= {round(max(datos) - min(datos), 4)} \\end{{aligned}}"},
            "Varianza": {"resultado": round(varianza, 4), "procedimiento": proc_var},
            "Desviación Estándar": {"resultado": round(desviacion, 4), "procedimiento": proc_desv},
            "Coeficiente de Variación": {"resultado": f"{round(cv, 2)}%", "procedimiento": proc_cv}
        }

    # 3. POSICIÓN (Cuartiles y Modal Extendida)
    if "posicion" in opciones:
        n_calc = (n - 1) if n % 2 != 0 else n
        q1, q2, q3 = np.percentile(datos, [25, 50, 75])
        
        resultados["posicion"] = {
            "Primer Cuartil (Q1)": {"resultado": round(q1, 4), "procedimiento": f"\\begin{{aligned}} \\text{{Pos }} Q_1 &= \\frac{{1 \\cdot {n_calc}}}{{4}} = {1 * n_calc / 4} \\\\ Q_1 &= {round(q1, 4)} \\end{{aligned}}"},
            "Segundo Cuartil (Q2 / Mediana)": {"resultado": round(q2, 4), "procedimiento": f"\\begin{{aligned}} \\text{{Pos }} Q_2 &= \\frac{{2 \\cdot {n_calc}}}{{4}} = {2 * n_calc / 4} \\\\ Q_2 &= {round(q2, 4)} \\end{{aligned}}"},
            "Tercer Cuartil (Q3)": {"resultado": round(q3, 4), "procedimiento": f"\\begin{{aligned}} \\text{{Pos }} Q_3 &= \\frac{{3 \\cdot {n_calc}}}{{4}} = {3 * n_calc / 4} \\\\ Q_3 &= {round(q3, 4)} \\end{{aligned}}"}
        }

        # Generar listas completas para el Modal (Deciles y Percentiles)
        deciles = [{"k": k, "pos": round(k * n_calc / 10, 2), "val": round(np.percentile(datos, k * 10), 4)} for k in range(1, 10)]
        percentiles = [{"k": k, "pos": round(k * n_calc / 100, 2), "val": round(np.percentile(datos, k), 4)} for k in range(1, 100)]
        
        resultados["posicion_extendida"] = {
            "n_calc": n_calc,
            "deciles": deciles,
            "percentiles": percentiles
        }

    # 4. MEDIAS ESPECIALES
    if "especiales" in opciones:
        resultados["especiales"] = {}
        
        if all(x != 0 for x in datos):
            inversos = [1/x for x in datos]
            suma_inversos = sum(inversos)
            armonica = n / suma_inversos
            formato_inv = "\\frac{{1}}{{{}}}" 
            serie_inversos = formatear_serie(datos, formato=formato_inv)
            proc_arm = (
                f"\\begin{{aligned}} "
                f"H &= \\frac{{n}}{{\\sum \\frac{{1}}{{x_i}}}} \\\\ "
                f"H &= \\frac{{{n}}}{{{serie_inversos}}} \\\\ "
                f"H &= \\frac{{{n}}}{{{round(suma_inversos, 4)}}} \\\\ "
                f"H &= {round(armonica, 4)} "
                f"\\end{{aligned}}"
            )
            resultados["especiales"]["Media Armónica (H)"] = {"resultado": round(armonica, 4), "procedimiento": proc_arm}
        else:
            resultados["especiales"]["Media Armónica (H)"] = {"resultado": "N/A", "procedimiento": "\\text{No aplicable (el conjunto contiene ceros)}"}

        if all(x > 0 for x in datos):
            geometrica = float(stats.gmean(datos))
            serie_prod = formatear_serie(datos, separador=" \\cdot ")
            proc_geom = (
                f"\\begin{{aligned}} "
                f"G &= \\sqrt[{n}]{{x_1 \\cdot x_2 \\cdots x_n}} \\\\ "
                f"G &= \\sqrt[{n}]{{{serie_prod}}} \\\\ "
                f"G &= {round(geometrica, 4)} "
                f"\\end{{aligned}}"
            )
            resultados["especiales"]["Media Geométrica (G)"] = {"resultado": round(geometrica, 4), "procedimiento": proc_geom}
        else:
            resultados["especiales"]["Media Geométrica (G)"] = {"resultado": "N/A", "procedimiento": "\\text{No aplicable (contiene valores \\le 0)}"}

        if n >= 3:
            k = 3
            moviles = []
            proc_movil = f"\\begin{{aligned}} \\text{{Orden }} k={k} \\text{{ (primeros valores de la ventana):}} \\\\ "
            for i in range(len(datos) - k + 1):
                ventana = datos[i:i+k]
                mm = sum(ventana)/k
                moviles.append(mm)
                if i < 3: 
                    ventana_str = formatear_serie(ventana, separador=" + ")
                    proc_movil += f"MM_{{{i+1}}} &= \\frac{{{ventana_str}}}{{{k}}} = {round(mm, 4)} \\\\ "
            if len(moviles) > 3: proc_movil += "\\dots \\\\"
            proc_movil += "\\end{aligned}"
            resultados["especiales"]["Media Móvil (Orden 3)"] = {"resultado": f"Serie ({len(moviles)} datos)", "procedimiento": proc_movil}
        else:
            resultados["especiales"]["Media Móvil (Orden 3)"] = {"resultado": "N/A", "procedimiento": "\\text{Requiere mínimo 3 datos}"}

    # 5. PROBABILIDAD (Tabla)
    if "probabilidad" in opciones:
        valores_unicos, frecuencias_abs = np.unique(datos, return_counts=True)
        probabilidades = frecuencias_abs / n
        tabla = [{"valor": float(v), "fi": int(f), "probabilidad": round(p, 4), "porcentaje": f"{round(p * 100, 2)}%"} for v, f, p in zip(valores_unicos, frecuencias_abs, probabilidades)]
        resultados["probabilidad_tabla"] = tabla

    # 6. GRÁFICO HISTOGRAMA
    counts, bin_edges = np.histogram(datos, bins='auto')
    etiquetas_bins = [f"{round(bin_edges[i], 2)} a {round(bin_edges[i+1], 2)}" for i in range(len(counts))]
    resultados["graficos"] = {"etiquetas": etiquetas_bins, "frecuencias": counts.tolist()}

    return resultados

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/contingencia')
def contingencia():
    return render_template('contingencia.html')

@app.route('/calcular', methods=['POST'])
def calcular():
    es_poblacion = request.form.get('tipo_datos') == 'poblacion'
    opciones = request.form.getlist('opciones')
    aplicar_muestreo = request.form.get('aplicar_muestreo') == 'on'
    tipo_muestreo = request.form.get('tipo_muestreo')
    
    if not opciones: return jsonify({"error": "Selecciona al menos un cálculo."}), 400

    datos_crudos = []
    if 'archivo_excel' in request.files and request.files['archivo_excel'].filename != '':
        file = request.files['archivo_excel']
        df = pd.read_excel(file)
        columna = df.select_dtypes(include=[np.number]).columns[0]
        datos_crudos = df[columna].dropna().tolist()
    else:
        texto = request.form.get('datos_manuales', '')
        try:
            datos_crudos = [float(x.strip()) for x in texto.split(',') if x.strip()]
        except ValueError:
            return jsonify({"error": "Ingresa solo números."}), 400

    if not datos_crudos: return jsonify({"error": "No hay datos válidos."}), 400

    info_muestreo_texto = None
    poblacion_original = len(datos_crudos)

    if aplicar_muestreo:
        try:
            tamano_muestra = int(request.form.get('tamano_muestra', 0))
            num_grupos = int(request.form.get('num_grupos', 2))
            
            if tamano_muestra <= 0 or tamano_muestra >= poblacion_original:
                return jsonify({"error": "Tamaño de muestra inválido."}), 400

            if tipo_muestreo == 'aleatorio':
                datos_crudos = random.sample(datos_crudos, tamano_muestra)
                info_muestreo_texto = f"Aleatorio Simple (n={tamano_muestra})"
            elif tipo_muestreo == 'sistematico':
                k_salto = poblacion_original // tamano_muestra
                arranque = random.randint(0, k_salto - 1)
                datos_crudos = datos_crudos[arranque::k_salto][:tamano_muestra]
                info_muestreo_texto = f"Sistemático (k={k_salto}, n={tamano_muestra})"
            elif tipo_muestreo == 'estratificado':
                datos_ordenados = sorted(datos_crudos)
                k, m = divmod(poblacion_original, num_grupos)
                estratos = [datos_ordenados[i*k+min(i, m):(i+1)*k+min(i+1, m)] for i in range(num_grupos)]
                muestra_estratificada = []
                for estrato in estratos:
                    n_estrato = int(round(len(estrato) / poblacion_original * tamano_muestra))
                    if n_estrato > 0: muestra_estratificada.extend(random.sample(estrato, min(n_estrato, len(estrato))))
                while len(muestra_estratificada) > tamano_muestra: muestra_estratificada.pop()
                while len(muestra_estratificada) < tamano_muestra: muestra_estratificada.append(random.choice(datos_crudos))
                datos_crudos = muestra_estratificada
                info_muestreo_texto = f"Estratificado ({num_grupos} grupos, n={tamano_muestra})"
            elif tipo_muestreo == 'conglomerados':
                k, m = divmod(poblacion_original, num_grupos)
                conglomerados = [datos_crudos[i*k+min(i, m):(i+1)*k+min(i+1, m)] for i in range(num_grupos)]
                tam_promedio_grupo = poblacion_original / num_grupos
                grupos_a_elegir = min(max(1, int(round(tamano_muestra / tam_promedio_grupo))), num_grupos)
                datos_crudos = [item for sublist in random.sample(conglomerados, grupos_a_elegir) for item in sublist]
                info_muestreo_texto = f"Por Conglomerados ({grupos_a_elegir} de {num_grupos} grupos, n={len(datos_crudos)})"

            es_poblacion = False
        except ValueError:
            return jsonify({"error": "Parámetros de muestreo inválidos."}), 400

    resultados = calcular_estadisticas(datos_crudos, es_poblacion, opciones, info_muestreo_texto)
    return jsonify(resultados)

if __name__ == '__main__':
    app.run(debug=True)