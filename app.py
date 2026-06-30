import streamlit as st
import pandas as pd
from io import BytesIO
from collections import deque, Counter

# =========================
# RUOLI
# =========================

RUOLI = {
    "Por": {"Vel":4,"Res":3,"Int":3,"Par":1,"Cp":5,"Cro":4,"Adf":5},
    "Dif": {"Vel":2,"Res":2,"Int":3,"Pas":4,"Cp":4,"Con":1,"Cro":4},
    "Med": {"Vel":3,"Res":2,"Int":4,"Pas":4,"Cp":3,"Con":2,"Cro":4},
    "Cen": {"Vel":4,"Res":2,"Int":3,"Pas":4,"Tir":4,"Cp":3,"Con":4,"Adf":5},
    "Ala": {"Vel":2,"Res":4,"Int":3,"Tir":4,"Cp":2,"Con":4,"Cro":1},
    "Pun": {"Vel":3,"Res":4,"Int":3,"Pas":4,"Tir":1,"Cp":3},
    "Ari": {"Vel":4,"Res":4,"Int":3,"Tir":2,"Cdt":1,"Cp":3}
}

W = {1:10,2:7,3:4,4:2,5:1,6:0}
H_FACTOR = {"H2":2,"H3":3,"H4":4}
L_FACTOR = {"L2":2,"L1":3}

def score_ruolo(ruolo, h1, h2, l1, l2, H, L):
    pesi = RUOLI[ruolo]
    h_factor = H_FACTOR.get(H, 2)
    l_factor = L_FACTOR.get(L, 2)

    score = 0

    for s in [h1, h2]:
        if s in pesi:
            score += W[pesi[s]] * h_factor

    for s in [l1, l2]:
        if s in pesi:
            w = pesi[s]
            penalty = W[w] * l_factor

            if w <= 2:
                score -= penalty * 1.8
            elif w == 3:
                score -= penalty * 1.3
            elif w == 4:
                score -= penalty * 0.3
            else:
                score -= penalty * 0.1

    return score


def calcola_ruoli(df):
    out = []

    for _, r in df.iterrows():
        nome = r["Nome"]
        H = r["H"]
        L = r["L"]

        h1, h2, l1, l2 = r["H1"], r["H2"], r["L1"], r["L2"]

        scores = {}

        for ru in RUOLI:
            scores[ru] = score_ruolo(ru, h1, h2, l1, l2, H, L)

        scores = {k: max(v, 0) for k, v in scores.items()}
        tot = sum(scores.values())

        probs = {k: (v / tot if tot > 0 else 0) for k, v in scores.items()}

        sorted_roles = sorted(probs.items(), key=lambda x: x[1], reverse=True)

        primary_role, primary_val = sorted_roles[0]
        secondary_role, secondary_val = sorted_roles[1]

        row = {
            "Nome": nome,
            "H": H,
            "L": L,
            "H1": h1,
            "H2": h2,
            "L1": l1,
            "L2": l2,
            "Ruolo_Primario": primary_role,
            "Ruolo_Secondario": secondary_role,
            "Confidenza": round((primary_val - secondary_val) * 100, 1)
        }

        for k in RUOLI:
            row[k] = round(probs[k] * 100, 1)

        out.append(row)

    return pd.DataFrame(out)


# =========================
# TRAINING
# =========================

TARGET = {
    "Por": {"Vel":7,"Res":7,"Int":6,"Par":10,"Cp":3,"Cro":7,"Adf":4},
    "Dif": {"Vel":8,"Res":8,"Int":5,"Pas":6,"Cp":4,"Con":9,"Cro":7},
    "Med": {"Vel":7,"Res":8,"Int":6,"Pas":7,"Cp":7,"Con":9,"Cro":7},
    "Cen": {"Vel":7,"Res":8,"Int":6,"Pas":7,"Tir":6,"Cp":7,"Con":6,"Cro":6},
    "Ala": {"Vel":9,"Res":6,"Int":5,"Tir":3,"Cp":8,"Con":3,"Cro":9},
    "Pun": {"Vel":8,"Res":6,"Int":5,"Pas":6,"Tir":9,"Cp":8},
    "Ari": {"Vel":8,"Res":6,"Int":5,"Tir":9,"Cdt":8,"Cp":7}
}

PRIORITY = {
    "Dif": {"Con":1,"Vel":2,"Res":2,"Int":3,"Pas":4,"Cp":4,"Cro":4},
    "Med": {"Con":2,"Pas":2,"Int":4,"Vel":3,"Res":2,"Cp":3,"Cro":4},
    "Cen": {"Pas":2,"Tir":2,"Con":4,"Vel":4,"Res":2,"Cp":3,"Cro":4},
    "Ala": {"Cro":1,"Vel":2,"Tir":2,"Cp":2,"Res":4,"Con":4,"Int":3},
    "Pun": {"Tir":1,"Vel":3,"Pas":4,"Cp":3,"Res":4,"Int":3},
    "Ari": {"Cdt":1,"Tir":2,"Vel":4,"Res":4,"Cp":3,"Int":3},
    "Por": {"Par":1,"Vel":2,"Res":3,"Int":3,"Cp":4,"Cro":4}
}

SKILLS = ["Vel","Res","Int","Pas","Tir","Cdt","Par","Cp","Con","Cro","Adf"]


def training_engine(df_g, df_r):
    df = pd.merge(df_r, df_g, on="Nome")

    out = []
    WINDOW = 6

    for _, r in df.iterrows():

        nome = r["Nome"]
        ruolo = r["Ruolo_Primario"]

        if ruolo not in TARGET:
            continue

        state = {s: r.get(s, 0) for s in SKILLS}
        target = TARGET[ruolo]
        priority = PRIORITY[ruolo]

        history = deque(maxlen=WINDOW)

        while True:

            candidates = {}

            for s in SKILLS:

                if target.get(s, 0) <= 0:
                    continue

                if state[s] >= target[s]:
                    continue

                gap = target[s] - state[s]
                p = priority.get(s, 5)

                score = (6 - p) * 60 + gap * 5

                if len(history) > 0 and history[-1] == s:
                    score -= 120
                elif len(history) > 1 and history[-2] == s:
                    score -= 60

                freq = Counter(history)[s]
                score -= freq * 10

                if state[s] < 3:
                    score += 15

                candidates[s] = score

            if not candidates:
                break

            skill = max(candidates, key=candidates.get)

            state[skill] += 1
            history.append(skill)

            out.append({
                "Nome": nome,
                "Ruolo": ruolo,
                "Skill": skill,
                "Start": state[skill] - 1,
                "End": state[skill]
            })

    return pd.DataFrame(out)


def build_matrix(df_g, df_plan):
    matrix_rows = []

    for nome in df_g["Nome"].unique():

        init = df_g[df_g["Nome"] == nome].iloc[0]
        state = {s: init.get(s, 0) for s in SKILLS}

        player_plan = df_plan[df_plan["Nome"] == nome]

        evolution = {s: [state[s]] for s in SKILLS}

        for _, step in player_plan.iterrows():
            state[step["Skill"]] += 1
            for s in SKILLS:
                evolution[s].append(state[s])

        max_steps = len(next(iter(evolution.values())))

        for s in SKILLS:
            row = {"Nome": nome, "Skill": s}
            for i in range(max_steps):
                row[f"T{i+1}"] = evolution[s][i]
            matrix_rows.append(row)

        matrix_rows.append({"Nome": None, "Skill": None})

    return pd.DataFrame(matrix_rows)


# =========================
# STREAMLIT APP
# =========================

st.title("Scouting Manager ⚽")

file = st.file_uploader("Carica file Excel", type=["xlsx"])

if file:

    df_g = pd.read_excel(file, sheet_name="Giocatori")

    if st.button("Esegui analisi"):

        df_r = calcola_ruoli(df_g)
        df_plan = training_engine(df_g, df_r)
        df_matrix = build_matrix(df_g, df_plan)

        output = BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_g.to_excel(writer, sheet_name="Giocatori", index=False)
            df_r.to_excel(writer, sheet_name="Ruoli", index=False)
            df_plan.to_excel(writer, sheet_name="Training_Plan", index=False)
            df_matrix.to_excel(writer, sheet_name="Training_Matrix", index=False)

        st.download_button(
            "Scarica Excel finale",
            data=output.getvalue(),
            file_name="Scouting_Manager_output.xlsx"
        )
