"""
Pipeline: frequencies_clean.csv -> auto_corpus.json
Genera JSON con top15_words (para arbol por palabra),
tablas de contingencia, Bayes y Markov agregados.
"""
import pandas as pd
import numpy as np
import json, os

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, 'docs', 'frequencies_clean.csv'))

df['ai_total'] = df['freq_notebookLM'] + df['freq_GLM'] + df['freq_Gemini']

TOTAL_HUMANO = int(df['freq_humano'].sum())
TOTAL_NB     = int(df['freq_notebookLM'].sum())
TOTAL_GLM    = int(df['freq_GLM'].sum())
TOTAL_GEMINI = int(df['freq_Gemini'].sum())
TOTAL_AI     = TOTAL_NB + TOTAL_GLM + TOTAL_GEMINI
TOTAL_ALL    = TOTAL_HUMANO + TOTAL_AI

# ---- 1. Top 15 palabras globales ----
top15 = df.nlargest(15, 'freq_total')
top15_words = []
for _, row in top15.iterrows():
    top15_words.append({
        "palabra": row['palabra'].capitalize(),
        "freq_humano":       int(row['freq_humano']),
        "freq_Gemini":       int(row['freq_Gemini']),
        "freq_notebookLM":   int(row['freq_notebookLM']),
        "freq_GLM":          int(row['freq_GLM']),
        "freq_ia":           int(row['ai_total']),
        "freq_total":        int(row['freq_total'])
    })

# ---- 2. Tablas de contingencia (agregadas) ----
top15_set = set(top15['palabra'])
H_TOP15  = int(df.loc[df['palabra'].isin(top15_set), 'freq_humano'].sum())
AI_TOP15 = int(df.loc[df['palabra'].isin(top15_set), 'ai_total'].sum())

shared_mask = (df['freq_humano'] > 0) & (df['ai_total'] > 0)
honly_mask  = (df['freq_humano'] > 0) & (df['ai_total'] == 0)

H_FUNCIONAL  = int(df.loc[shared_mask, 'freq_humano'].sum())
H_CONTENIDO  = int(df.loc[honly_mask,  'freq_humano'].sum())
AI_FUNCIONAL = int(df.loc[shared_mask, 'ai_total'].sum())
AI_CONTENIDO = int(df.loc[honly_mask,  'ai_total'].sum())

contingency_tables = [
    {
        "id": "T1",
        "row_var": "Origen",
        "col_var": "Top15",
        "rows": ["Humano", "IA"],
        "cols": ["Si", "No"],
        "values": [
            [H_TOP15, TOTAL_HUMANO - H_TOP15],
            [AI_TOP15, TOTAL_AI - AI_TOP15]
        ]
    },
    {
        "id": "T2",
        "row_var": "Herramienta",
        "col_var": "Frecuencia",
        "rows": ["Gemini", "ChatGLM", "NoteBookLM"],
        "cols": ["Alta", "Media", "Baja"],
        "values": [
            [
                int((df['freq_Gemini'] >= 5).sum()),
                int(((df['freq_Gemini'] >= 2) & (df['freq_Gemini'] < 5)).sum()),
                int((df['freq_Gemini'] < 2).sum())
            ],
            [
                int((df['freq_GLM'] >= 5).sum()),
                int(((df['freq_GLM'] >= 2) & (df['freq_GLM'] < 5)).sum()),
                int((df['freq_GLM'] < 2).sum())
            ],
            [
                int((df['freq_notebookLM'] >= 5).sum()),
                int(((df['freq_notebookLM'] >= 2) & (df['freq_notebookLM'] < 5)).sum()),
                int((df['freq_notebookLM'] < 2).sum())
            ]
        ]
    },
    {
        "id": "T3",
        "row_var": "Tipo",
        "col_var": "Origen",
        "rows": ["Funcional", "Contenido"],
        "cols": ["Humano", "IA"],
        "values": [
            [H_FUNCIONAL, AI_FUNCIONAL],
            [H_CONTENIDO, AI_CONTENIDO]
        ]
    }
]

# ---- 3. Bayes (6, agregados) ----
P_HUMANO = TOTAL_HUMANO / TOTAL_ALL
P_IA     = TOTAL_AI / TOTAL_ALL
P_GEMINI = TOTAL_GEMINI / TOTAL_ALL
P_GLM    = TOTAL_GLM / TOTAL_ALL
P_NB     = TOTAL_NB / TOTAL_ALL
P_TOP15  = (H_TOP15 + AI_TOP15) / TOTAL_ALL
P_NO_TOP15 = 1 - P_TOP15

TOTAL_ALTA = int(df.loc[df['freq_total'] >= 5, 'freq_total'].sum())
TOTAL_BAJA = int(df.loc[df['freq_total'] < 2, 'freq_total'].sum())
P_ALTA = TOTAL_ALTA / TOTAL_ALL
P_BAJA = TOTAL_BAJA / TOTAL_ALL

def bayes(tid, target, formula, num, den, res):
    return {
        "id": tid,
        "target": target,
        "formula": formula,
        "num": round(num, 4),
        "den": round(den, 4),
        "result": round(res, 4)
    }

bayes_probs = []

# B1: P(Gemini | IA)
p_ia_given_gem = 1.0
num = p_ia_given_gem * P_GEMINI
den = P_IA
res = num / den
bayes_probs.append(bayes(
    "B1", "P(Gemini | IA)",
    "P(IA|Gemini)*P(Gemini)/P(IA)",
    num, den, res
))

# B2: P(Top15_Si | Humano)
p_h_given_top15 = H_TOP15 / (H_TOP15 + AI_TOP15)
num = p_h_given_top15 * P_TOP15
den = P_HUMANO
res = H_TOP15 / TOTAL_HUMANO
bayes_probs.append(bayes(
    "B2", "P(Top15_Si | Humano)",
    "P(Humano|Top15_Si)*P(Top15_Si)/P(Humano)",
    num, den, res
))

# B3: P(ChatGLM | Frec_Alta)
p_alta_given_glm = df.loc[df['freq_total'] >= 5, 'freq_GLM'].sum() / TOTAL_GLM
num = p_alta_given_glm * P_GLM
den = P_ALTA
res = num / den
bayes_probs.append(bayes(
    "B3", "P(ChatGLM | Frec_Alta)",
    "P(Frec_Alta|ChatGLM)*P(ChatGLM)/P(Frec_Alta)",
    num, den, res
))

# B4: P(Humano | Funcional)
p_func_given_h = H_FUNCIONAL / TOTAL_HUMANO
p_funcional = (H_FUNCIONAL + AI_FUNCIONAL) / TOTAL_ALL
num = p_func_given_h * P_HUMANO
den = p_funcional
res = H_FUNCIONAL / (H_FUNCIONAL + AI_FUNCIONAL)
bayes_probs.append(bayes(
    "B4", "P(Humano | Funcional)",
    "P(Funcional|Humano)*P(Humano)/P(Funcional)",
    num, den, res
))

# B5: P(NoteBookLM | Top15_No)
nb_not_top15 = TOTAL_NB - int(df.loc[df['palabra'].isin(top15_set), 'freq_notebookLM'].sum())
p_notop_given_nb = nb_not_top15 / TOTAL_NB
num = p_notop_given_nb * P_NB
den = P_NO_TOP15
res = num / den
bayes_probs.append(bayes(
    "B5", "P(NoteBookLM | Top15_No)",
    "P(Top15_No|NoteBookLM)*P(NoteBookLM)/P(Top15_No)",
    num, den, res
))

# B6: P(IA | Frec_Baja)
p_baja_given_ia = df.loc[df['freq_total'] < 2, 'ai_total'].sum() / TOTAL_AI
num = p_baja_given_ia * P_IA
den = P_BAJA
res = num / den
bayes_probs.append(bayes(
    "B6", "P(IA | Frec_Baja)",
    "P(Frec_Baja|IA)*P(IA)/P(Frec_Baja)",
    num, den, res
))

# ---- 4. Markov 4x4 (Humano, Gemini, NoteBookLM, ChatGLM) ----
def dominant(row):
    s = {"Humano": row['freq_humano'], "Gemini": row['freq_Gemini'],
         "NoteBookLM": row['freq_notebookLM'], "ChatGLM": row['freq_GLM']}
    return max(s, key=s.get)

df['dominant'] = df.apply(dominant, axis=1)
df_s = df.sort_values('freq_total', ascending=False)
states_4 = ["Humano", "Gemini", "NoteBookLM", "ChatGLM"]
si4 = {s: i for i, s in enumerate(states_4)}
tc4 = np.zeros((4, 4))
doms = df_s['dominant'].tolist()
for i in range(len(doms)-1):
    tc4[si4[doms[i]]][si4[doms[i+1]]] += 1
M4 = np.zeros((4, 4))
for i in range(4):
    rs = tc4[i].sum()
    M4[i] = tc4[i]/rs if rs > 0 else [0.25]*4

v4 = np.array([1.0, 0.0, 0.0, 0.0])
sim4 = [{"step": 0, "probs": [round(x,4) for x in v4.tolist()]}]
for step in range(1, 8):
    v4 = v4 @ M4
    sim4.append({"step": step, "probs": [round(x,4) for x in v4.tolist()]})

# Steady state
v_ss = np.array([1.0, 0.0, 0.0, 0.0])
for _ in range(50):
    v_ss = v_ss @ M4

markov = {
    "states": states_4,
    "matrix": [[round(x,4) for x in row] for row in M4.tolist()],
    "simulation": sim4,
    "steady_state": [round(x,4) for x in v_ss.tolist()]
}

# ---- 5. Datos para Red Bayesiana (BN) 3-capas ----
# Capa 0: 4 fuentes (marginales)
# Capa 1: A / A-bar (Top15 Si / No, condicional a fuente)
# Capa 2: IA / H (condicional a Top15)
P_HUMANO_BN = TOTAL_HUMANO / TOTAL_ALL
P_GEMINI_BN = TOTAL_GEMINI / TOTAL_ALL
P_NB_BN     = TOTAL_NB / TOTAL_ALL
P_GLM_BN    = TOTAL_GLM / TOTAL_ALL

top15_set_bn = set(top15['palabra'])
p_top15_given_humano = int(df.loc[df['palabra'].isin(top15_set_bn), 'freq_humano'].sum()) / TOTAL_HUMANO
p_top15_given_gemini = int(df.loc[df['palabra'].isin(top15_set_bn), 'freq_Gemini'].sum()) / TOTAL_GEMINI
p_top15_given_nb     = int(df.loc[df['palabra'].isin(top15_set_bn), 'freq_notebookLM'].sum()) / TOTAL_NB
p_top15_given_glm    = int(df.loc[df['palabra'].isin(top15_set_bn), 'freq_GLM'].sum()) / TOTAL_GLM

T15_TOTAL = H_TOP15 + AI_TOP15
NOT15_TOTAL = TOTAL_ALL - T15_TOTAL

p_ia_given_A    = AI_TOP15 / T15_TOTAL if T15_TOTAL else 0
p_humano_given_A = H_TOP15 / T15_TOTAL if T15_TOTAL else 0
p_ia_given_Abar    = (TOTAL_AI - AI_TOP15) / NOT15_TOTAL if NOT15_TOTAL else 0
p_humano_given_Abar = (TOTAL_HUMANO - H_TOP15) / NOT15_TOTAL if NOT15_TOTAL else 0

# Semantica de A = "Palabra en Top15 global (alta frecuencia)"
# Semantica de A-bar = "Palabra NO en Top15 global (frecuencia media/baja)"

bn_data = {
    "description": "Red Bayesiana de 3 capas: Origen -> Fuentes -> Uso (A/A-bar) -> OrigenFinal (IA/H)",
    "source_totals": {
        "F1": TOTAL_HUMANO,
        "F2": TOTAL_GEMINI,
        "F3": TOTAL_NB,
        "F4": TOTAL_GLM
    },
    "layers": [
        {
            "id": "estado0",
            "label": "Estado 0: Fuentes de informacion",
            "nodes": [
                {"id": "F1", "label": "F1: Humano\n(libro)",         "marginal": round(P_HUMANO_BN, 4)},
                {"id": "F2", "label": "F2: Gemini",                  "marginal": round(P_GEMINI_BN, 4)},
                {"id": "F3", "label": "F3: NoteBookLM",              "marginal": round(P_NB_BN, 4)},
                {"id": "F4", "label": "F4: ChatGLM",                 "marginal": round(P_GLM_BN, 4)}
            ]
        },
        {
            "id": "estado1",
            "label": "Estado 1: Frecuencia (Top15)",
            "nodes": [
                {
                    "id": "A",
                    "label": "A\n(Top15 Si)",
                    "cpt": {
                        "given": ["F1","F2","F3","F4"],
                        "description": "P(A | Fi) = proporcion de tokens de la fuente Fi que estan en el Top 15 global",
                        "values": {
                            "F1": round(p_top15_given_humano, 4),
                            "F2": round(p_top15_given_gemini, 4),
                            "F3": round(p_top15_given_nb, 4),
                            "F4": round(p_top15_given_glm, 4)
                        }
                    }
                },
                {
                    "id": "Abar",
                    "label": "A\u0304\n(Top15 No)",
                    "cpt": {
                        "given": ["F1","F2","F3","F4"],
                        "description": "P(A-bar | Fi) = 1 - P(A | Fi)",
                        "values": {
                            "F1": round(1 - p_top15_given_humano, 4),
                            "F2": round(1 - p_top15_given_gemini, 4),
                            "F3": round(1 - p_top15_given_nb, 4),
                            "F4": round(1 - p_top15_given_glm, 4)
                        }
                    }
                }
            ]
        },
        {
            "id": "estado2",
            "label": "Estado 2: Origen del token",
            "nodes": [
                {
                    "id": "IA",
                    "label": "IA",
                    "cpt": {
                        "given": ["A","Abar"],
                        "description": "P(IA | Top15) = proporcion de tokens generados por IA dado el estado de frecuencia",
                        "values": {
                            "A":    round(p_ia_given_A, 4),
                            "Abar": round(p_ia_given_Abar, 4)
                        }
                    }
                },
                {
                    "id": "H",
                    "label": "H\n(Humano)",
                    "cpt": {
                        "given": ["A","Abar"],
                        "description": "P(Humano | Top15) = proporcion de tokens humanos dado el estado de frecuencia",
                        "values": {
                            "A":    round(p_humano_given_A, 4),
                            "Abar": round(p_humano_given_Abar, 4)
                        }
                    }
                }
            ]
        }
    ],
    "edges": [
        {"from": "F1", "to": "A"},  {"from": "F1", "to": "Abar"},
        {"from": "F2", "to": "A"},  {"from": "F2", "to": "Abar"},
        {"from": "F3", "to": "A"},  {"from": "F3", "to": "Abar"},
        {"from": "F4", "to": "A"},  {"from": "F4", "to": "Abar"},
        {"from": "A",  "to": "IA"}, {"from": "A",  "to": "H"},
        {"from": "Abar", "to": "IA"}, {"from": "Abar", "to": "H"}
    ]
}

# ---- 6. Ensamblar ----
output = {
    "top15_words": top15_words,
    "tree": None,
    "contingency_tables": contingency_tables,
    "bayes_probs": bayes_probs,
    "markov": markov,
    "bn_data": bn_data
}

out_path = os.path.join(BASE, 'static', 'data', 'auto_corpus.json')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print("auto_corpus.json generado correctamente")
print(f"  Top 15 palabras: {len(top15_words)}")
print(f"  Total tokens: {TOTAL_ALL} (Humano={TOTAL_HUMANO}, IA={TOTAL_AI})")
print(f"  Tablas contingencia: {len(contingency_tables)}")
print(f"  Bayes: {len(bayes_probs)}")
print(f"  Markov: {len(markov['states'])} estados")
n_nodes = sum(len(l['nodes']) for l in bn_data['layers'])
print(f"  BN: {n_nodes} nodos en {len(bn_data['layers'])} capas, {len(bn_data['edges'])} aristas")
print(f"  --> {out_path}")
print(f"  --> {out_path}")
