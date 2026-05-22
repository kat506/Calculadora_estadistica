import os
import re
import json
import pandas as pd
from collections import Counter
from openpyxl.styles import Font

# Stopwords en español (lista ampliada para un mejor análisis de datos y evitar ruido)
STOPWORDS_ES = set([
    "de", "la", "que", "el", "en", "y", "a", "los", "se", "del", "las",
    "un", "por", "con", "no", "una", "su", "para", "es", "como", "más",
    "lo", "al", "sus", "pero", "o", "este", "si", "esta", "sobre",
    "entre", "cuando", "también", "todo", "era", "ha", "hasta", "muy",
    "desde", "porque", "yo", "hasta", "hay", "son", "tiene", "ya", "le",
    "sin", "fui", "vez", "me", "nos", "te", "qué", "él", "ella", "ellos",
    "ellas", "nosotros", "vosotros", "mi", "mis", "tu", "tus", "ti",
    "sí", "ni", "eso", "esto", "aquí", "allí", "así", "donde", "quien",
    "solo", "tan", "tanto", "pues", "bien", "cómo", "cual", "cuales",
    "cada", "ser", "hacer", "estado", "había", "hecho", "puede", "pueden",
    "uno", "dos", "tres", "años", "año", "parte", "tiempo", "vida", "día",
    "días", "forma", "caso", "aunque", "sino", "mismo", "mismos", "misma",
    "mismas", "algún", "alguna", "algunos", "algunas", "nada", "todo",
    "todos", "todas", "otro", "otra", "otros", "otras", "además", "después",
    "siempre", "nunca", "hoy", "luego", "ahora", "antes", "durante", "casi",
    "hacia", "fue", "han", "suya", "suyo", "suyos", "suyas"
])

def limpiar_texto_espanol(texto: str) -> str:
    """
    Normaliza texto en español:
    - Minúsculas
    - Conserva acentos, ñ, ü
    - Elimina puntuación, números y símbolos
    - Colapsa espacios múltiples
    """
    texto = texto.lower()
    texto = re.sub(r'[^a-záéíóúüñ\s]', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def extraer_fuente(nombre_archivo: str) -> str:
    """
    Extrae la fuente del nombre del archivo y categoriza en las 3 IAs o Humano.
    """
    nombre_lower = nombre_archivo.lower()
    if 'notebooklm' in nombre_lower:
        return 'notebookLM'
    elif 'gemini' in nombre_lower:
        return 'Gemini'
    elif 'gml' in nombre_lower or 'glm' in nombre_lower:
        return 'GLM'
    else:
        # Se asume humano si no es ninguna de las IAs
        return 'humano'

def procesar_corpus(carpeta_entrada: str, carpeta_salida: str = "salida_limpieza"):
    os.makedirs(carpeta_salida, exist_ok=True)
    
    contadores = {}
    metadatos = {}
    
    print("Leyendo archivos y filtrando stopwords para un mejor análisis...")
    for archivo in os.listdir(carpeta_entrada):
        if not archivo.endswith('.txt'):
            continue
            
        ruta = os.path.join(carpeta_entrada, archivo)
        with open(ruta, 'r', encoding='utf-8') as f:
            texto_crudo = f.read()
            
        fuente = extraer_fuente(archivo)
        texto_limpio = limpiar_texto_espanol(texto_crudo)
        
        # Separar en palabras y filtrar stopwords y palabras muy cortas (ej. < 3 letras)
        palabras_crudas = texto_limpio.split()
        palabras = [p for p in palabras_crudas if p not in STOPWORDS_ES and len(p) > 2]
        
        # Acumular frecuencias por fuente
        if fuente not in contadores:
            contadores[fuente] = Counter()
        contadores[fuente].update(palabras)
        
        # Guardar metadatos por archivo
        metadatos[archivo] = {
            "fuente": fuente,
            "tokens_totales_originales": len(palabras_crudas),
            "tokens_limpios_filtrados": len(palabras),
            "tokens_unicos": len(set(palabras))
        }
        
    print("Limpieza y conteo finalizado. Construyendo base de frecuencias...")
    
    # -------------------------------------------------------------------------
    # Generar CSV Base
    # -------------------------------------------------------------------------
    todas_palabras = set()
    for contador in contadores.values():
        todas_palabras.update(contador.keys())
        
    df = pd.DataFrame({"palabra": sorted(list(todas_palabras))})
    
    for fuente, contador in contadores.items():
        df[f"freq_{fuente}"] = df["palabra"].map(lambda p: contador.get(p, 0))
        
    col_freq = [c for c in df.columns if c.startswith("freq_")]
    df["freq_total"] = df[col_freq].sum(axis=1)
    df = df.sort_values("freq_total", ascending=False).reset_index(drop=True)
    
    ruta_csv = os.path.join(carpeta_salida, "frequencies_clean.csv")
    df.to_csv(ruta_csv, index=False, encoding="utf-8")
    
    # -------------------------------------------------------------------------
    # Generar Excel: Top 15 palabras mas frecuentes (comparacion directa)
    # -------------------------------------------------------------------------
    print("Generando Excel: Top 15 palabras globales con desglose por fuente...")
    ruta_excel = os.path.join(carpeta_salida, "Frecuencias_Comparacion_IA_vs_Humano.xlsx")

    fuentes_orden = ['humano', 'Gemini', 'notebookLM', 'GLM']
    top15 = df.head(15).copy()

    with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
        # ── Hoja 1: Top 15 Global ──
        ws1 = writer.book.create_sheet('Top15_Global', 0)

        ws1['A1'] = 'Top 15 palabras mas frecuentes del corpus (frecuencia de uso por fuente)'
        ws1['A1'].font = Font(bold=True, size=13)

        ws1['A3'] = '#'
        ws1['B3'] = 'Palabra'
        ws1['C3'] = 'Humano'
        ws1['D3'] = 'Gemini'
        ws1['E3'] = 'NoteBookLM'
        ws1['F3'] = 'ChatGLM'
        ws1['G3'] = 'Total'
        ws1['H3'] = '% Humano'
        ws1['I3'] = '% IA'
        ws1['J3'] = 'IA dominante'

        for idx, (_, row) in enumerate(top15.iterrows()):
            r = 4 + idx
            ia_total_row = row['freq_Gemini'] + row['freq_notebookLM'] + row['freq_GLM']
            total_row = row['freq_total']
            p_humano = row['freq_humano'] / total_row * 100 if total_row else 0
            p_ia = ia_total_row / total_row * 100 if total_row else 0

            ia_sources = {
                'Gemini': row['freq_Gemini'],
                'NoteBookLM': row['freq_notebookLM'],
                'ChatGLM': row['freq_GLM']
            }
            ia_dominante = max(ia_sources, key=ia_sources.get)

            ws1.cell(row=r, column=1, value=idx + 1)
            ws1.cell(row=r, column=2, value=row['palabra'].capitalize())
            ws1.cell(row=r, column=3, value=int(row['freq_humano']))
            ws1.cell(row=r, column=4, value=int(row['freq_Gemini']))
            ws1.cell(row=r, column=5, value=int(row['freq_notebookLM']))
            ws1.cell(row=r, column=6, value=int(row['freq_GLM']))
            ws1.cell(row=r, column=7, value=int(total_row))
            ws1.cell(row=r, column=8, value=round(p_humano, 1))
            ws1.cell(row=r, column=9, value=round(p_ia, 1))
            ws1.cell(row=r, column=10, value=ia_dominante)

        ws1.column_dimensions['A'].width = 5
        ws1.column_dimensions['B'].width = 16
        for col in ['C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']:
            ws1.column_dimensions[col].width = 14

        # ── Hoja 2: Top 15 por fuente (cruce: palabra vs fuente) ──
        ws2 = writer.book.create_sheet('Top15_Cruce')
        ws2['A1'] = 'Matriz de frecuencias: Top 15 palabras x Fuente'
        ws2['A1'].font = Font(bold=True, size=13)

        ws2['A3'] = 'Palabra'
        for j, fuente in enumerate(fuentes_orden):
            ws2.cell(row=3, column=2 + j, value=fuente)
        ws2.cell(row=3, column=6, value='Total')
        ws2.cell(row=3, column=7, value='Razon IA/Humano')

        for idx, (_, row) in enumerate(top15.iterrows()):
            r = 4 + idx
            ws2.cell(row=r, column=1, value=row['palabra'].capitalize())
            for j, fuente in enumerate(fuentes_orden):
                ws2.cell(row=r, column=2 + j, value=int(row[f'freq_{fuente}']))
            ws2.cell(row=r, column=6, value=int(row['freq_total']))
            ia_total = row['freq_Gemini'] + row['freq_notebookLM'] + row['freq_GLM']
            razon = round(ia_total / max(row['freq_humano'], 1), 2)
            ws2.cell(row=r, column=7, value=razon)

        # Fila de totales
        r_total = 4 + 15
        ws2.cell(row=r_total, column=1, value='TOTAL')
        for j, fuente in enumerate(fuentes_orden):
            ws2.cell(row=r_total, column=2 + j, value=int(top15[f'freq_{fuente}'].sum()))
        ws2.cell(row=r_total, column=6, value=int(top15['freq_total'].sum()))

        for col in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
            ws2.column_dimensions[col].width = 15

    # Guardar metadatos
    ruta_json = os.path.join(carpeta_salida, "metadata.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)
        
    print(f"\nArchivos guardados en: {carpeta_salida}/")
    
    return ruta_excel

if __name__ == "__main__":
    CARPETA_TXT = "data_raw"  
    procesar_corpus(CARPETA_TXT)