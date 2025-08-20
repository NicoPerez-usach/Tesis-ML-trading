# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 19:55:34 2025

@author: naxxm
"""
#%% 1
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, GRU, Dense, SpatialDropout1D, Conv1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import BinaryCrossentropy
np.random.seed(42)
tf.random.set_seed(42)

#%% 2
ruta = r"C:\Users\naxxm\OneDrive\Escritorio\tesis\df_final.csv"
df_final = pd.read_csv(ruta)
print("DataFrame shape:", df_final.shape)
df_final.head()

#%% 3
def calculate_sma(prices, window):
    return np.convolve(prices, np.ones(window)/window, mode='valid')

def calculate_ema(prices, window):
    ema = [np.mean(prices[:window])]
    alpha = 2 / (window + 1)
    for price in prices[window:]:
        ema.append(alpha * price + (1 - alpha) * ema[-1])
    return np.array(ema)

def calculate_rsi(prices, window=14):
    deltas = np.diff(prices)
    gains = np.maximum(deltas, 0)
    losses = -np.minimum(deltas, 0)
    avg_gain = np.convolve(gains, np.ones(window)/window, mode='valid')
    avg_loss = np.convolve(losses, np.ones(window)/window, mode='valid')
    rs = avg_gain / (avg_loss + 1e-6)
    rsi = 100 - (100 / (1 + rs))
    return np.concatenate((np.full(window, 50), rsi))

def calculate_macd(prices, fast=12, slow=26):
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    diff = len(ema_slow) - len(ema_fast)
    if diff > 0:
        ema_slow = ema_slow[diff:]
    else:
        ema_fast = ema_fast[-diff:]
    return ema_fast - ema_slow

#%% 4
sma_window = 14
ema_window = 14
rsi_window = 14
macd_fast = 12
macd_slow = 26
close_cols = [col for col in df_final.columns if col.endswith('_Close')]
for col in close_cols:
    ticker = col.replace('_Close', '')
    precios = df_final[col].values
    if np.isnan(precios).all():
        continue
    try:
        sma = calculate_sma(precios, sma_window)
        df_final[f"{ticker}_SMA"] = np.append([np.nan]*(len(precios)-len(sma)), sma)
        ema = calculate_ema(precios, ema_window)
        df_final[f"{ticker}_EMA"] = np.append([np.nan]*(len(precios)-len(ema)), ema)
        rsi = calculate_rsi(precios, rsi_window)
        df_final[f"{ticker}_RSI"] = rsi[:len(precios)]
        macd = calculate_macd(precios, macd_fast, macd_slow)
        df_final[f"{ticker}_MACD"] = np.append([np.nan]*(len(precios)-len(macd)), macd)
    except Exception as e:
        print(f"Error en {ticker}: {e}")

#%% 5
tickers = sorted(set(col.split('_')[0] for col in df_final.columns if '_' in col and col != 'Date'))
columnas_ordenadas = ['Date']
for ticker in tickers:
    cols_ticker = [col for col in df_final.columns if col.startswith(f"{ticker}_") and col not in columnas_ordenadas]
    columnas_ordenadas.extend(cols_ticker)
df_final = df_final[columnas_ordenadas]
print("Primeras columnas:", df_final.columns[:12].tolist())

#%% 6
H = 3
WINDOW = 5
EPISODES = 1200
ALPHA = 0.1
GAMMA = 0.2
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 0.995
RULE_WEIGHT = 0.25
NEUTRAL_PENALTY = 0.25

#%% 6.1 — Escalado MinMax [-1, 1]
SCALING_MODE = "on"   # "off" | "on" | "both"

class MinMax1DRange:
    """Min-Max a un rango arbitrario (por defecto [-1, 1]). Ajusta SOLO con train."""
    def __init__(self, feature_range=(-1.0, 1.0)):
        self.a, self.b = feature_range
        self.min_ = 0.0
        self.max_ = 1.0
        self.range_ = 1.0

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.min_ = float(np.nanmin(x))
        self.max_ = float(np.nanmax(x))
        self.range_ = max(1e-9, self.max_ - self.min_)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        # y = a + (x - min) * (b - a) / (max - min)
        return self.a + (x - self.min_) * (self.b - self.a) / self.range_

    def transform_value(self, v):
        return self.a + (float(v) - self.min_) * (self.b - self.a) / self.range_

    def inverse_value(self, y):
        # x = min + (y - a) * (max - min) / (b - a)
        return self.min_ + (float(y) - self.a) * self.range_ / (self.b - self.a)


def fit_scalers_minmax(train_dict):
    keys = ["prices", "sma", "rsi", "macd", "ema"]
    return {k: MinMax1DRange((-1.0, 1.0)).fit(train_dict[k]) for k in keys}

def transform_with_scalers_minmax(d, scalers):
    return {k: scalers[k].transform(d[k]) for k in d}

def thresholds_in_scaled_space_minmax(scalers):
    # Mapear umbrales BASE -> espacio normalizado [-1,1]
    rsi_mid = scalers["rsi"].transform_value(50.0)     # 50 (base) -> rsi_mid (escala [-1,1])
    macd_zero = scalers["macd"].transform_value(0.0)   # 0 (base)   -> centro en escala
    macd_band = abs(scalers["macd"].transform_value(0.01) - macd_zero)  # ancho de banda |MACD|<0.01
    return rsi_mid, macd_zero, macd_band

#%% 7 
def _train_q_sin_core(prices, window_size, h, episodes, alpha, gamma, eps_start, eps_end, eps_decay,
                      prices_reward=None):
    n_states = len(prices) - window_size - h
    if n_states <= 0:
        return np.zeros((0, 3))
    Q = np.zeros((n_states, 3))
    eps = eps_start
    use_reward_base = (prices_reward is not None)

    for _ in range(episodes):
        for s in range(n_states):
            a = np.random.randint(0, 3) if np.random.rand() < eps else np.argmax(Q[s])
            cp_idx = s + window_size - 1
            np_idx = cp_idx + h

            cp_base = prices_reward[cp_idx] if use_reward_base else prices[cp_idx]
            npv_base = prices_reward[np_idx] if use_reward_base else prices[np_idx]

            reward = 0.0
            if a == 2:
                reward = (npv_base - cp_base) / (cp_base + 1e-9)
            elif a == 0:
                reward = (cp_base - npv_base) / (cp_base + 1e-9)
            reward = max(-1.0, min(1.0, reward))

            if s < n_states - 1:
                Q[s, a] += alpha * (reward + gamma * np.max(Q[s + 1]) - Q[s, a])

        eps *= eps_decay
        if eps < eps_end:
            eps = eps_end
    return Q

def entrenar_q_sin_indicadores(prices, window_size=WINDOW, h=H, episodes=EPISODES,
                                alpha=ALPHA, gamma=GAMMA, eps_start=EPS_START,
                                eps_end=EPS_END, eps_decay=EPS_DECAY, prices_reward=None):
    prices = prices.astype(np.float64)
    if prices_reward is not None:
        prices_reward = prices_reward.astype(np.float64)
    return _train_q_sin_core(prices, window_size, h, episodes, alpha, gamma, eps_start, eps_end, eps_decay,
                             prices_reward=prices_reward)

#%% 8
def _train_q_con_core(prices, sma, rsi, macd, ema, window_size, h, episodes,
                      alpha, gamma, eps_start, eps_end, eps_decay, rule_w, neutral_pen,
                      prices_reward=None, rsi_mid=50.0, macd_zero=0.0, macd_band=0.01):
    n_states = len(prices) - window_size - h
    if n_states <= 0:
        return np.zeros((0, 3))
    Q = np.zeros((n_states, 3))
    eps = eps_start
    use_reward_base = (prices_reward is not None)

    for _ in range(episodes):
        for s in range(n_states):
            a = np.random.randint(0, 3) if np.random.rand() < eps else np.argmax(Q[s])
            cp_idx = s + window_size - 1
            np_idx = cp_idx + h

            cp_base = prices_reward[cp_idx] if use_reward_base else prices[cp_idx]
            npv_base = prices_reward[np_idx] if use_reward_base else prices[np_idx]

            reward = 0.0
            if a == 2:
                reward = (npv_base - cp_base) / (cp_base + 1e-9)
            elif a == 0:
                reward = (cp_base - npv_base) / (cp_base + 1e-9)

            bonus = 0.0
            cp = prices[cp_idx]; sma_v = sma[cp_idx]; ema_v = ema[cp_idx]
            rsi_v = rsi[cp_idx]; macd_v = macd[cp_idx]

            if a == 2:  # BUY
                if cp > sma_v: bonus += 1.0
                if cp > ema_v: bonus += 1.0
                if rsi_v > rsi_mid: bonus += 1.0
                if macd_v > macd_zero: bonus += 1.0
            elif a == 0:  # SELL
                if cp < sma_v: bonus += 1.0
                if cp < ema_v: bonus += 1.0
                if rsi_v < rsi_mid: bonus += 1.0
                if macd_v < macd_zero: bonus += 1.0

            if abs(macd_v - macd_zero) < macd_band:
                bonus -= neutral_pen

            reward = max(-1.0, min(1.0, reward + rule_w * bonus))

            if s < n_states - 1:
                Q[s, a] += alpha * (reward + gamma * np.max(Q[s + 1]) - Q[s, a])

        eps *= eps_decay
        if eps < eps_end:
            eps = eps_end
    return Q


def entrenar_q_con_indicadores(prices, sma, rsi, macd, ema, window_size=WINDOW, h=H,
                               episodes=EPISODES, alpha=ALPHA, gamma=GAMMA,
                               eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
                               rule_weight=RULE_WEIGHT, neutral_penalty=NEUTRAL_PENALTY,
                               prices_reward=None, rsi_mid=50.0, macd_zero=0.0, macd_band=0.01):
    prices = prices.astype(np.float64)
    sma = sma.astype(np.float64); rsi = rsi.astype(np.float64)
    macd = macd.astype(np.float64); ema = ema.astype(np.float64)
    if prices_reward is not None:
        prices_reward = prices_reward.astype(np.float64)
    return _train_q_con_core(prices, sma, rsi, macd, ema, window_size, h, episodes,
                             alpha, gamma, eps_start, eps_end, eps_decay,
                             rule_weight, neutral_penalty,
                             prices_reward=prices_reward, rsi_mid=rsi_mid,
                             macd_zero=macd_zero, macd_band=macd_band)


#%% 9
def preparar_datos_q_learning(df_final, ticker, window_size=WINDOW, h=H):
    d = pd.DataFrame({
        "prices": df_final[f"{ticker}_Close"],
        "sma":    df_final[f"{ticker}_SMA"],
        "rsi":    df_final[f"{ticker}_RSI"],
        "macd":   df_final[f"{ticker}_MACD"],
        "ema":    df_final[f"{ticker}_EMA"],
    }).dropna()  
    
    WARMUP = max(WINDOW, h, 26)
    if len(d) <= WARMUP:
        return {"prices": d["prices"].values, "sma": d["sma"].values, "rsi": d["rsi"].values,
                "macd": d["macd"].values, "ema": d["ema"].values}, \
               {"prices": d["prices"].values, "sma": d["sma"].values, "rsi": d["rsi"].values,
                "macd": d["macd"].values, "ema": d["ema"].values}

    d = d.iloc[WARMUP:].copy()

    precios = d["prices"].values
    sma     = d["sma"].values
    rsi     = d["rsi"].values
    macd    = d["macd"].values
    ema     = d["ema"].values

    split = int(len(precios) * 0.8)

    train = {
        "prices": precios[:split],
        "sma":    sma[:split],
        "rsi":    rsi[:split],
        "macd":   macd[:split],
        "ema":    ema[:split],
    }
    test = {
        "prices": precios[split - window_size:],
        "sma":    sma[split - window_size:],
        "rsi":    rsi[split - window_size:],
        "macd":   macd[split - window_size:],
        "ema":    ema[split - window_size:],
    }
    return train, test

#%% 10
def predecir_q(Q, prices, window_size=WINDOW, h=H):
    n_states = len(prices) - window_size - h
    n_states = min(Q.shape[0], max(0, n_states))
    return [int(np.argmax(Q[s])) for s in range(n_states)]

#%% 11
def evaluar_q_learning(predicciones, precios_test, window_size=WINDOW, h=H):
    n_states = max(0, len(precios_test) - window_size - h)
    n_states = min(n_states, len(predicciones))
    if n_states == 0:
        return {"accuracy": np.nan, "f1": np.nan, "confusion_matrix": np.array([[0,0],[0,0]])}
    cp_idx = np.arange(window_size, window_size + n_states)
    np_idx = cp_idx + h
    y_true = (precios_test[np_idx] - precios_test[cp_idx] > 0).astype(int)
    y_pred = np.array([1 if a == 2 else 0 for a in predicciones[:n_states]])
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    matriz = confusion_matrix(y_true, y_pred)
    print(f"Accuracy: {acc:.2f} | F1: {f1:.2f}\n{matriz}")
    return {"accuracy": acc, "f1": f1, "confusion_matrix": matriz}

#%% 12 — Loop principal (entrenamiento y predicción) con y sin normalizar
tickers = sorted(set(col.split('_')[0] for col in df_final.columns if col.endswith('_Close')))

modes = ["off", "on"] if SCALING_MODE == "both" else [SCALING_MODE]
store_q_modes = {m: {} for m in modes}
resultados_q_learning_all = []

for ticker in tickers:
    try:
        print(f"\nProcesando {ticker}...")  # Print útil para ver el progreso del código en consola
        train, test = preparar_datos_q_learning(df_final, ticker, window_size=WINDOW, h=H)

        for mode in modes:
            if mode == "on":
                # Escalado MinMax [-1,1] AJUSTADO SOLO CON TRAIN
                scalers = fit_scalers_minmax(train)
                train_s = transform_with_scalers_minmax(train, scalers)
                rsi_mid, macd_zero, macd_band = thresholds_in_scaled_space_minmax(scalers)

                # Entrenar con arrays NORMALIZADOS, recompensa con precios BASE (train["prices"])
                Q_sin = entrenar_q_sin_indicadores(
                    train_s["prices"], window_size=WINDOW, h=H,
                    prices_reward=train["prices"]
                )
                preds_sin = predecir_q(Q_sin, test["prices"], window_size=WINDOW, h=H)
                res_sin = evaluar_q_learning(preds_sin, test["prices"], window_size=WINDOW, h=H)

                Q_con = entrenar_q_con_indicadores(
                    train_s["prices"], train_s["sma"], train_s["rsi"], train_s["macd"], train_s["ema"],
                    window_size=WINDOW, h=H,
                    rule_weight=RULE_WEIGHT, neutral_penalty=NEUTRAL_PENALTY,
                    prices_reward=train["prices"],  # recompensa en base
                    rsi_mid=rsi_mid, macd_zero=macd_zero, macd_band=macd_band  # umbrales mapeados
                )

            else:
                # Modo SIN normalización (flujo original)
                Q_sin = entrenar_q_sin_indicadores(train["prices"], window_size=WINDOW, h=H)
                preds_sin = predecir_q(Q_sin, test["prices"], window_size=WINDOW, h=H)
                res_sin = evaluar_q_learning(preds_sin, test["prices"], window_size=WINDOW, h=H)

                Q_con = entrenar_q_con_indicadores(
                    train["prices"], train["sma"], train["rsi"], train["macd"], train["ema"],
                    window_size=WINDOW, h=H,
                    rule_weight=RULE_WEIGHT, neutral_penalty=NEUTRAL_PENALTY
                )

            # Predicción y evaluación CON indicadores
            preds_con = predecir_q(Q_con, test["prices"], window_size=WINDOW, h=H)
            res_con = evaluar_q_learning(preds_con, test["prices"], window_size=WINDOW, h=H)

            etiqueta = "Normalizado [-1,1]" if mode == "on" else "No normalizado"
            resultados_q_learning_all.append({
                "Modo": etiqueta,
                "Ticker": ticker,
                "Accuracy_sin": res_sin["accuracy"], "F1_sin": res_sin["f1"],
                "Accuracy_con": res_con["accuracy"], "F1_con": res_con["f1"]
            })

            store_q_modes[mode][ticker] = {
                "Q_sin": Q_sin, "Q_con": Q_con,
                "test_prices": test["prices"],
                "preds_sin": preds_sin, "preds_con": preds_con
            }

    except Exception as e:
        print(f"Error en {ticker}: {e}")


#%% 13 — Resúmenes y CSVs por modo (métricas de clasificación)
df_q_results_all = pd.DataFrame(resultados_q_learning_all)

ruta_base = r"C:\Users\naxxm\OneDrive\Escritorio\tesis"
os.makedirs(ruta_base, exist_ok=True)

for etiqueta in ["No normalizado", "Normalizado [-1,1]"]:
    if etiqueta in df_q_results_all["Modo"].unique():
        df_q = (df_q_results_all[df_q_results_all["Modo"] == etiqueta]
                .sort_values(by="Accuracy_con", ascending=False))

        mejoran_q = (df_q["Accuracy_con"] > df_q["Accuracy_sin"]).sum()
        print(f"\nRESUMEN FINAL Q-LEARNING ({etiqueta})")
        print(f"Empresas que mejoran con indicadores: {mejoran_q} / {len(df_q)}")
        print(f"Accuracy promedio SIN: {df_q['Accuracy_sin'].mean():.4f}")
        print(f"Accuracy promedio CON: {df_q['Accuracy_con'].mean():.4f}")
        print(f"F1 promedio SIN: {df_q['F1_sin'].mean():.4f}")
        print(f"F1 promedio CON: {df_q['F1_con'].mean():.4f}")
        print("\nComparación Q-learning")
        print(df_q)

        suf = "raw" if etiqueta == "No normalizado" else "norm_minmax_pm1_1"
        ruta_csv = os.path.join(ruta_base, f"resultados_q_learning_{suf}.csv")
        df_q.to_csv(ruta_csv, sep=';', index=False)
        print(f"CSV Q-learning ({etiqueta}): {ruta_csv}")

#%% 14
def simular_portafolio_realista(precios, predicciones, window_size, capital_inicial, comision, stop, frac):
    capital = capital_inicial
    acciones = 0
    precio_compra = 0.0
    n = len(predicciones)
    valores = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = i + window_size
        p = precios[idx]
        a = predicciones[i]
        if acciones > 0 and precio_compra > 0.0:
            if p < precio_compra * (1.0 - stop):
                capital += acciones * p * (1.0 - comision)
                acciones = 0
                precio_compra = 0.0
                a = 1
        if a == 2:
            if capital >= p:
                monto = capital * frac
                cant = int(monto // p)
                if cant > 0:
                    capital -= cant * p * (1.0 + comision)
                    acciones += cant
                    precio_compra = p
        elif a == 0 and acciones > 0:
            capital += acciones * p * (1.0 - comision)
            acciones = 0
            precio_compra = 0.0
        valores[i] = capital + acciones * p
    last_idx = window_size + n - 1
    if acciones > 0:
        capital += acciones * precios[last_idx] * (1.0 - comision)
        acciones = 0
        valores[-1] = capital
    return valores

#%% 15 — Simulación de portafolio por modo (con tus parámetros)
df_port_q_modes = {}  # guardamos el DataFrame de cada modo para el resumen de la celda 16

for mode, store_q in store_q_modes.items():
    etiqueta = "Normalizado [-1,1]" if mode == "on" else "No normalizado"
    resultados_finales_q = []

    for ticker, obj in store_q.items():
        try:
            precios_test = obj["test_prices"]
            preds_sin = np.array(obj["preds_sin"], dtype=np.int64)
            preds_con = np.array(obj["preds_con"], dtype=np.int64)

            vals_sin = simular_portafolio_realista(precios_test, preds_sin, WINDOW, 1000.0, 0.005, 0.15, 0.5)
            vals_con = simular_portafolio_realista(precios_test, preds_con, WINDOW, 1000.0, 0.005, 0.15, 0.5)

            resultados_finales_q.append({
                "Ticker": ticker,
                "Final_sin": float(vals_sin[-1]),
                "Final_con": float(vals_con[-1])
            })

            store_q[ticker]["serie_sin"] = vals_sin
            store_q[ticker]["serie_con"] = vals_con

        except Exception as e:
            print(f"Error en simulación de {ticker} ({etiqueta}): {e}")

    df_port_q_modes[mode] = pd.DataFrame(resultados_finales_q)



#%% 16 — Resumen del portafolio por modo (impresiones y ordenamientos)
capital_inicial = 1000.0

for mode, df_port_q in df_port_q_modes.items():
    etiqueta = "Normalizado [-1,1]" if mode == "on" else "No normalizado"
    if df_port_q.empty:
        print(f"\nRESUMEN PORTAFOLIO Q-LEARNING ({etiqueta}) — SIN DATOS")
        continue

    empresas_ganan_sin = (df_port_q['Final_sin'] > capital_inicial).sum()
    empresas_ganan_con = (df_port_q['Final_con'] > capital_inicial).sum()
    estrategia_mejor_con = (df_port_q['Final_con'] > df_port_q['Final_sin']).sum()
    promedio_final_sin = df_port_q['Final_sin'].mean()
    promedio_final_con = df_port_q['Final_con'].mean()

    print(f"\nRESUMEN PORTAFOLIO Q-LEARNING ({etiqueta})")
    print(f"Empresas que ganan SIN: {empresas_ganan_sin} / {len(df_port_q)}")
    print(f"Empresas que ganan CON: {empresas_ganan_con} / {len(df_port_q)}")
    print(f"CON > SIN en: {estrategia_mejor_con}")
    print(f"Promedio final SIN: ${promedio_final_sin:.2f}")
    print(f"Promedio final CON: ${promedio_final_con:.2f}")
    print(df_port_q.sort_values(by='Final_con', ascending=False))


#%% 17
for mode, store in store_q_modes.items():
    etiqueta = "norm" if mode == "on" else "raw"
    carpeta = Path(f"graficos_q_portafolio_{etiqueta}")
    carpeta.mkdir(exist_ok=True)

    for ticker, obj in store.items():
        if "serie_sin" in obj and "serie_con" in obj:
            y1 = obj["serie_sin"]
            y2 = obj["serie_con"]
            m = min(len(y1), len(y2))
            x = range(1, m + 1)
            plt.figure(figsize=(9, 4.5))
            plt.plot(x, y1[:m], label="Q sin indicadores")
            plt.plot(x, y2[:m], label="Q con indicadores")
            plt.title(f"Evolución del valor del portafolio Q - {ticker} ({'Normalizado [-1,1]' if mode=='on' else 'No normalizado'})")
            plt.xlabel("Días (tramo de test)")
            plt.ylabel("Valor del portafolio (USD)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            out_path = carpeta / f"{ticker}_q_portafolio_{etiqueta}.png"
            plt.savefig(out_path, dpi=150)
            plt.close()

#%% 18
def entrenar_rf_binario(df_final, ticker):
    df_temp = pd.DataFrame()
    df_temp["Close"] = df_final[f"{ticker}_Close"]
    df_temp["return_1d"] = df_temp["Close"].pct_change()
    df_temp["target"] = (df_temp["return_1d"].shift(-1) > 0).astype(int)
    df_temp.dropna(inplace=True)
    X = df_temp[["return_1d"]]
    y = df_temp["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestClassifier(n_estimators=1000, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{ticker} - RF binario")
    print(f"Accuracy: {acc:.2f} | F1: {f1:.2f}")
    print(classification_report(y_test, y_pred))
    return acc, f1, y_pred, df_temp["Close"].values[-len(X_test):]

#%% 19
tickers = sorted(set(col.split("_")[0] for col in df_final.columns if col.endswith("_Close")))
resultados_rf_binario = []
store_rf = {}
for ticker in tickers:
    try:
        acc, f1, preds, precios_test = entrenar_rf_binario(df_final, ticker)
        resultados_rf_binario.append({"Ticker": ticker, "Accuracy": acc, "F1_Score": f1})
        store_rf[ticker] = {"precios_test": precios_test, "preds": preds}
    except Exception as e:
        print(f"Error en {ticker}: {e}")
        resultados_rf_binario.append({"Ticker": ticker, "Accuracy": np.nan, "F1_Score": np.nan, "Error": str(e)})

#%% 20
df_rf_binario = pd.DataFrame(resultados_rf_binario)
df_rf_binario = df_rf_binario.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
df_rf_binario_clean = df_rf_binario.dropna(subset=["Accuracy", "F1_Score"])
prom_accuracy_rf = df_rf_binario_clean["Accuracy"].mean()
prom_f1_rf = df_rf_binario_clean["F1_Score"].mean()
print("\nRESUMEN FINAL RANDOM FOREST")
print(f"Accuracy promedio: {prom_accuracy_rf:.4f}")
print(f"F1 promedio: {prom_f1_rf:.4f}")
print(df_rf_binario)
df_rf_binario.to_csv(r"C:\Users\naxxm\OneDrive\Escritorio\tesis\resultados_rf_binario.csv", index=False)
print("CSV RF:", r"C:\Users\naxxm\OneDrive\Escritorio\tesis\resultados_rf_binario.csv")

#%% 21
def simular_portafolio_rf(precios, predicciones, capital_inicial=1000, comision=0.005, porcentaje_stoploss=0.15, fraccion_compra=0.5):
    capital = capital_inicial
    acciones = 0
    precio_compra = None
    valores = []
    for i in range(len(predicciones)):
        precio_actual = precios[i]
        accion = predicciones[i]
        if acciones > 0 and precio_compra is not None:
            if precio_actual < precio_compra * (1 - porcentaje_stoploss):
                capital += acciones * precio_actual * (1 - comision)
                acciones = 0
                precio_compra = None
                accion = 0
        if accion == 1 and capital >= precio_actual:
            monto = capital * fraccion_compra
            cantidad = int(monto // precio_actual)
            if cantidad > 0:
                capital -= cantidad * precio_actual * (1 + comision)
                acciones += cantidad
                precio_compra = precio_actual
        elif accion == 0 and acciones > 0:
            capital += acciones * precio_actual * (1 - comision)
            acciones = 0
            precio_compra = None
        valores.append(capital + acciones * precio_actual)
    return valores

#%% 22
resultados_portafolio_rf = []
for ticker in df_rf_binario_clean["Ticker"]:
    try:
        precios = store_rf[ticker]["precios_test"]
        predicciones = store_rf[ticker]["preds"]
        valores = simular_portafolio_rf(precios, predicciones)
        resultados_portafolio_rf.append({"Ticker": ticker, "Valor_Final": valores[-1]})
        store_rf[ticker]["serie"] = valores
    except Exception as e:
        print(f"Error en {ticker}: {e}")

#%% 23
capital_inicial = 1000
if resultados_portafolio_rf:
    df_resumen_rf_portafolio = pd.DataFrame(resultados_portafolio_rf)
    df_resumen_rf_portafolio = df_resumen_rf_portafolio.sort_values(by="Valor_Final", ascending=False).reset_index(drop=True)
    empresas_ganan = (df_resumen_rf_portafolio["Valor_Final"] > capital_inicial).sum()
    promedio_final = df_resumen_rf_portafolio["Valor_Final"].mean()
    mediana_final = df_resumen_rf_portafolio["Valor_Final"].median()
    mejor = df_resumen_rf_portafolio.iloc[0]
    peor = df_resumen_rf_portafolio.iloc[-1]
    print("\nRESUMEN PORTAFOLIO RF")
    print(f"Empresas que ganan: {empresas_ganan} / {len(df_resumen_rf_portafolio)}")
    print(f"Promedio final: ${promedio_final:.2f}")
    print(f"Mediana final: ${mediana_final:.2f}")
    print(f"Mejor: {mejor['Ticker']} -> ${mejor['Valor_Final']:.2f}")
    print(f"Peor: {peor['Ticker']} -> ${peor['Valor_Final']:.2f}")
    print(df_resumen_rf_portafolio)

#%% 24
carpeta_rf = Path("graficos_rf_portafolio")
carpeta_rf.mkdir(exist_ok=True)
for ticker in df_rf_binario_clean["Ticker"]:
    if ticker in store_rf and "serie" in store_rf[ticker]:
        y = store_rf[ticker]["serie"]
        x = range(1, len(y) + 1)
        plt.figure(figsize=(9, 4.5))
        plt.plot(x, y, label="RF binario")
        plt.title(f"Evolución del valor del portafolio RF - {ticker}")
        plt.xlabel("Días (tramo de test)")
        plt.ylabel("Valor del portafolio (USD)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = carpeta_rf / f"{ticker}_rf_portafolio.png"
        plt.savefig(out_path, dpi=150)
        plt.show()
        plt.close()

#%% 25 — Helpers + preparar_datos_rnn_sin (split 4y/1y opcional + MinMax causal [-1,1])
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv1D, GRU, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

# ======= CONFIG SPLIT 80/20 =======
TRAIN_FRAC = 0.8

def _split_seq_indices(n_rows, window_size, train_frac=TRAIN_FRAC):
    n_seq = max(0, n_rows - window_size)
    if n_seq <= 0:
        return 0
    return int(n_seq * train_frac)

def _fit_idx_causal(n_rows, window_size, split_seq):
    return window_size + split_seq

def preparar_datos_rnn_sin(df, ticker, window_size=5, h=1):
    t = pd.DataFrame()
    t["Close"] = df[f"{ticker}_Close"]
    t["fwd_ret_h"] = t["Close"].pct_change(h).shift(-h)
    t["target"] = (t["fwd_ret_h"] > 0).astype(int)
    t.dropna(inplace=True)

    # escalado causal (MinMax [-1,1])
    cont = t[["Close"]].values
    split_seq = _split_seq_indices(len(t), window_size)
    fit_idx = _fit_idx_causal(len(t), window_size, split_seq)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(cont[:fit_idx])
    cont_scaled = scaler.transform(cont)

    # construir secuencias
    X, y = [], []
    N = len(t)
    for i in range(window_size, N):
        X.append(cont_scaled[i - window_size:i])
        y.append(t["target"].values[i])
    X = np.array(X); y = np.array(y)

    # split train/test en espacio de secuencias
    return X[:split_seq], X[split_seq:], y[:split_seq], y[split_seq:]



#%% 26 — preparar_datos_rnn_con (mismas reglas + MinMax causal solo en continuas)
def preparar_datos_rnn_con(df, ticker, window_size=5, h=1):
    t = pd.DataFrame()
    t["Close"] = df[f"{ticker}_Close"]
    t["SMA"]   = df[f"{ticker}_SMA"]
    t["EMA"]   = df[f"{ticker}_EMA"]
    t["RSI"]   = df[f"{ticker}_RSI"]
    t["MACD"]  = df[f"{ticker}_MACD"]

    # features continuas base
    t["ret_1d"] = t["Close"].pct_change()
    t["mom_5d"] = t["Close"].pct_change(5)
    t["vol_5d"] = t["ret_1d"].rolling(5).std()
    t["rsi_delta"] = t["RSI"].diff()
    t["macd_delta"] = t["MACD"].diff()
    t["close_to_sma"] = (t["Close"] - t["SMA"]) / t["SMA"]
    t["close_to_ema"] = (t["Close"] - t["EMA"]) / t["EMA"]
    t["sma_ema_gap"]  = (t["SMA"] - t["EMA"]) / t["EMA"]

    # NUEVO: slopes pro-tendencia (Murphy)
    t["sma_slope"] = t["SMA"].diff() / (t["SMA"].abs() + 1e-9)
    t["ema_slope"] = t["EMA"].diff() / (t["EMA"].abs() + 1e-9)

    # flags (binarios)
    t["flag_rsi_low"]  = (t["RSI"] < 30).astype(int)
    t["flag_rsi_high"] = (t["RSI"] > 70).astype(int)
    t["flag_macd_pos"] = (t["MACD"] > 0).astype(int)
    t["flag_price_above_sma"] = (t["Close"] > t["SMA"]).astype(int)
    t["flag_price_above_ema"] = (t["Close"] > t["EMA"]).astype(int)
    t["flag_neutral"] = (((t["RSI"] > 45) & (t["RSI"] < 55)) | (t["MACD"].abs() < 0.01)).astype(int)
    t["flag_rsi_trend_up"]   = (t["RSI"] > 50).astype(int)
    t["flag_rsi_trend_down"] = (t["RSI"] < 50).astype(int)

    # target binario a h días
    t["fwd_ret_h"] = t["Close"].pct_change(h).shift(-h)
    t["target"] = (t["fwd_ret_h"] > 0).astype(int)
    t.dropna(inplace=True)

    cols_cont = [
        "Close","SMA","EMA","RSI","MACD",
        "ret_1d","mom_5d","vol_5d",
        "rsi_delta","macd_delta",
        "close_to_sma","close_to_ema","sma_ema_gap",
        # NUEVO:
        "sma_slope","ema_slope"
    ]
    cols_flag = [
        "flag_rsi_low","flag_rsi_high","flag_macd_pos",
        "flag_price_above_sma","flag_price_above_ema","flag_neutral",
        "flag_rsi_trend_up","flag_rsi_trend_down"
    ]

    cont  = t[cols_cont].values
    flags = t[cols_flag].values

    split_seq = _split_seq_indices(len(t), window_size)
    fit_idx = _fit_idx_causal(len(t), window_size, split_seq)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(cont[:fit_idx])
    cont_scaled = scaler.transform(cont)

    data_all = np.concatenate([cont_scaled, flags], axis=1)

    X, y = [], []
    N = len(t)
    for i in range(window_size, N):
        X.append(data_all[i - window_size:i])
        y.append(t["target"].values[i])
    X = np.array(X); y = np.array(y)
    return X[:split_seq], X[split_seq:], y[:split_seq], y[split_seq:]


#%% 27
def predicciones_rnn(model, X, umbral=0.5):
    y_prob = model.predict(X, verbose=0).flatten()
    return (y_prob >= umbral).astype(int)

def obtener_precios_test_rnn(df, ticker, usar_indicadores=False, window_size=5, h=1):
    d = pd.DataFrame()
    d["Close"] = df[f"{ticker}_Close"]
    # horizonte h para que el criterio económico esté alineado con la etiqueta
    d["ret_h"] = d["Close"].pct_change(h)
    d["target"] = (d["ret_h"].shift(-h) > 0).astype(int)

    if usar_indicadores:
        d["SMA"] = df[f"{ticker}_SMA"]; d["RSI"] = df[f"{ticker}_RSI"]
        d["MACD"] = df[f"{ticker}_MACD"]; d["EMA"] = df[f"{ticker}_EMA"]

    d.dropna(inplace=True)

    # mismo split 80/20 que usaste para construir X/y (en espacio de secuencias)
    split_seq = _split_seq_indices(len(d), window_size)
    start_idx = window_size + split_seq

    precios_test = d["Close"].values[start_idx:]
    return precios_test



#%% 28
def obtener_precios_val_rnn(df, ticker, usar_indicadores=False, window_size=5, h=1, val_frac=0.1):
    d = pd.DataFrame()
    d["Close"] = df[f"{ticker}_Close"]
    d["ret_h"] = d["Close"].pct_change(h)
    d["target"] = (d["ret_h"].shift(-h) > 0).astype(int)

    if usar_indicadores:
        d["SMA"] = df[f"{ticker}_SMA"]; d["RSI"] = df[f"{ticker}_RSI"]
        d["MACD"] = df[f"{ticker}_MACD"]; d["EMA"] = df[f"{ticker}_EMA"]

    d.dropna(inplace=True)

    # train_seq coincide con la parte de train de tus secuencias (80%)
    train_seq = _split_seq_indices(len(d), window_size)
    val_seq   = int(max(1, train_seq * val_frac))  # 10% de train para validación interna
    train_tr_seq = max(0, train_seq - val_seq)

    start_idx = window_size + train_tr_seq
    end_idx   = start_idx + val_seq
    precios_val = d["Close"].values[start_idx:end_idx]
    return precios_val


#%% 29 — Pesos "Murphy trend-following" (sin look-ahead)
def calcular_pesos_rnn_con(df, ticker, window_size=5, h=1,
                           neutral_factor=0.7, rule_weight=0.2,
                           macd_band=0.01, rsi_mid=50):
    """
    Pesos de muestra pro-tendencia:
      - BUY: precio > SMA/EMA, RSI > 50, MACD > 0, pendientes de SMA/EMA > 0
      - SELL: precio < SMA/EMA, RSI < 50, MACD < 0, pendientes de SMA/EMA < 0
    'neutral' si RSI cerca de 50 o MACD ~ 0 (se atenúa el peso).
    """
    d = pd.DataFrame()
    d["Close"] = df[f"{ticker}_Close"]
    d["SMA"]   = df[f"{ticker}_SMA"]
    d["EMA"]   = df[f"{ticker}_EMA"]
    d["RSI"]   = df[f"{ticker}_RSI"]
    d["MACD"]  = df[f"{ticker}_MACD"]

    # target para saber si ese paso fue alcista/bajista a h días
    d["fwd_ret_h"] = d["Close"].pct_change(h).shift(-h)
    d["target"] = (d["fwd_ret_h"] > 0).astype(int)
    d.dropna(inplace=True)

    # pendientes (tendencia) — calculadas hasta j=i-1 (no mira al futuro)
    sma_diff = d["SMA"].diff()
    ema_diff = d["EMA"].diff()

    pesos = []
    N = len(d)
    for i in range(window_size, N):
        j = i - 1  # último punto disponible para decidir

        cp   = d["Close"].iloc[j]
        sma  = d["SMA"].iloc[j]
        ema  = d["EMA"].iloc[j]
        rsi  = d["RSI"].iloc[j]
        macd = d["MACD"].iloc[j]

        sma_slope = sma_diff.iloc[j]
        ema_slope = ema_diff.iloc[j]

        # --- Reglas de TENDENCIA (Murphy) ---
        buy_conf  = (
            int(cp > sma) +
            int(cp > ema) +
            int(rsi > rsi_mid) +
            int(macd > 0) +
            int(sma_slope > 0) +
            int(ema_slope > 0)
        )

        sell_conf = (
            int(cp < sma) +
            int(cp < ema) +
            int(rsi < rsi_mid) +
            int(macd < 0) +
            int(sma_slope < 0) +
            int(ema_slope < 0)
        )

        # Zona neutral: RSI cerca de 50 o MACD próximo a 0
        neutral = ((rsi_mid - 5 <= rsi <= rsi_mid + 5) or (abs(macd) < macd_band))

        y_i = int(d["target"].iloc[i])  # 1 = sube, 0 = baja
        w = 1.0 + rule_weight * (buy_conf if y_i == 1 else sell_conf)
        if neutral:
            w *= neutral_factor

        pesos.append(w)

    pesos = np.array(pesos, dtype=float)
    # split consistente con el de preparar_datos_rnn_con
    split_seq = _split_seq_indices(len(d), window_size)
    return pesos[:split_seq], pesos[split_seq:]

#%% 30
def encontrar_umbral_max_capital(y_prob_val, precios_val,
                                 umbral_min=0.30, umbral_max=0.70, paso=0.005,
                                 capital_inicial=1000, comision=0.005, stop=0.15, frac=0.5):
    def sim(precios, pred):
        capital = capital_inicial
        acciones = 0
        precio_compra = None
        for i in range(len(pred)):
            p = precios[i]
            a = pred[i]
            if acciones > 0 and precio_compra is not None and p < precio_compra * (1 - stop):
                capital += acciones * p * (1 - comision)
                acciones = 0
                precio_compra = None
                a = 0
            if a == 1 and capital >= p:
                monto = capital * frac
                cant = int(monto // p)
                if cant > 0:
                    capital -= cant * p * (1 + comision)
                    acciones += cant
                    precio_compra = p
            elif a == 0 and acciones > 0:
                capital += acciones * p * (1 - comision)
                acciones = 0
                precio_compra = None
        return capital + acciones * precios[-1]
    mejores = (None, -1e18)
    t = umbral_min
    while t <= umbral_max + 1e-9:
        pred = (y_prob_val >= t).astype(int)
        cap = sim(precios_val, pred)
        if cap > mejores[1]:
            mejores = (t, cap)
        t += paso
    return mejores[0]

#%% 31
def split_train_val_time(X, y, frac_val=0.1):
    n = len(X)
    i = int(n * (1 - frac_val))
    return X[:i], y[:i], X[i:], y[i:]

#%% 32 — Modelo y entrenamiento GENÉRICO (LSTM simple, misma arq. para SIN/CON)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import LSTM, Dense, Dropout, SpatialDropout1D, Input, Bidirectional
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.initializers import Constant
from tensorflow.keras.metrics import AUC
from tensorflow.keras import regularizers
import numpy as np
import tensorflow as tf

# ======= HYPERS FÁCILES DE TOCAR (recomendados para 5 años diarios) =======
# Arquitectura/entrenamiento
WINDOW_SIZE        = 5          # tamaño de ventana temporal
LSTM_UNITS         = 8          # 8/12/16 ok
DENSE_UNITS        = 8          # neuronas de la capa densa
DROPOUT            = 0.10       # dropout en LSTM
REC_DROPOUT        = 0.10       # recurrent_dropout en LSTM
SPATIAL_DROPOUT    = 0.10       # SpatialDropout1D sobre features de entrada
L2_REG             = 0.00       # regularización L2 (0.0 = sin L2)
BIDIRECTIONAL      = True      # usar Bidirectional(LSTM)
LR                 = 6e-4       # learning rate
CLIPNORM           = 1.0        # clipping para suavizar updates
LABEL_SMOOTH       = 0.00       # smoothing de etiquetas (0.0 = desactivado)
EPOCHS             = 150
BATCH_SIZE         = 5
H_RNN              = 3          # horizonte h días
VAL_FRAC           = 0.10       # tamaño del bloque de validación temporal (10% de train)
SHUFFLE_TRAIN      = False      # mantener orden temporal durante fit

# Early stopping / LR scheduler
ES_MONITOR         = "val_loss" # "val_loss" o "val_auc" suelen ir bien
ES_PATIENCE        = 12
ES_MIN_DELTA       = 1e-4
RLRP_MONITOR       = "val_loss" # "val_loss" o "val_auc"
RLRP_FACTOR        = 0.5
RLRP_PATIENCE      = 5
RLRP_MIN_LR        = 1e-5

# Selección de umbral por máximo capital (esto afecta las predicciones binarizadas -> accuracy)
UMBRAL_MIN         = 0.30
UMBRAL_MAX         = 0.70
UMBRAL_PASO        = 0.005
CAPITAL_INICIAL_UM = 1000       # parámetros de la simulación usada en la búsqueda de umbral
COMISION_UM        = 0.005
STOP_UM            = 0.15
FRACCION_COMPRA_UM = 0.5

# ======= POLÍTICAS DE PESOS =======
USE_CLASS_WEIGHT   = True       # balanceo por clase
USE_RULE_WEIGHTS   = True       # solo aplica al modelo CON

# Reproducibilidad básica
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def _build_lstm_simple(input_shape, initial_bias=None):
    """
    LSTM 1 capa + densa pequeña; salida sigmoide con bias inicial (=logit(prevalencia)).
    Todos los hiperparámetros relevantes son configurables arriba.
    """
    bias_init = Constant(float(initial_bias)) if initial_bias is not None else "zeros"
    reg = regularizers.l2(L2_REG) if L2_REG and L2_REG > 0 else None

    inp = Input(shape=input_shape)  # (timesteps, n_features)
    x = SpatialDropout1D(SPATIAL_DROPOUT)(inp)

    lstm_layer = LSTM(
        LSTM_UNITS,
        activation="tanh",
        dropout=DROPOUT,
        recurrent_dropout=REC_DROPOUT,
        return_sequences=False,
        kernel_regularizer=reg,
        recurrent_regularizer=reg
    )

    if BIDIRECTIONAL:
        x = Bidirectional(lstm_layer)(x)
    else:
        x = lstm_layer(x)

    x = Dropout(0.20)(x)
    x = Dense(DENSE_UNITS, activation="tanh", kernel_regularizer=reg)(x)
    out = Dense(1, activation="sigmoid", bias_initializer=bias_init)(x)

    model = Model(inp, out)
    opt = Adam(learning_rate=LR, clipnorm=CLIPNORM)
    loss = BinaryCrossentropy(label_smoothing=LABEL_SMOOTH)
    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=["accuracy", AUC(name="auc", curve="ROC")],
        weighted_metrics=["accuracy"]
    )
    return model

def _split_train_val_time_seq(X, y, val_frac=VAL_FRAC):
    n = len(X); i = int(n * (1 - val_frac))
    return X[:i], y[:i], X[i:], y[i:]

def _train_and_eval_generic(
    df, ticker,
    X_train, X_test, y_train, y_test,
    usar_indicadores: bool,
    w_train=None, w_val=None,
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    h=H_RNN
):
    # split temporal interno para validación
    X_tr, y_tr, X_val, y_val = _split_train_val_time_seq(X_train, y_train, val_frac=VAL_FRAC)

    # class_weight (si hay ambas clases)
    class_weight = None
    uniques = np.unique(y_tr)
    if USE_CLASS_WEIGHT and len(uniques) == 2:
        cw = compute_class_weight(class_weight='balanced', classes=np.array([0,1]), y=y_tr)
        class_weight = {0: float(cw[0]), 1: float(cw[1])}

    # ===== Bias inicial por prevalencia (logit(p)) =====
    p_pos = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
    initial_bias = None
    if 0.0 < p_pos < 1.0:
        initial_bias = np.log(p_pos / (1.0 - p_pos))

    # combinación sample_weight (reglas) × balanceo
    sw_tr = None; sw_val_cur = None
    if w_train is not None and USE_RULE_WEIGHTS:
        if class_weight is not None:
            w_pos, w_neg = class_weight[1], class_weight[0]
            sw_tr      = w_train[:len(X_tr)] * np.where(y_tr == 1, w_pos, w_neg)
            sw_val_cur = w_val[:len(X_val)]  * np.where(y_val == 1, w_pos, w_neg)
            class_weight = None  # evitar doble ponderación
        else:
            sw_tr      = w_train[:len(X_tr)]
            sw_val_cur = w_val[:len(X_val)]

    model = _build_lstm_simple(X_train.shape[1:], initial_bias=initial_bias)

    # Callbacks configurables
    es_mode = "max" if ES_MONITOR.lower().endswith(("auc", "accuracy", "acc")) else "min"
    rl_mode = "max" if RLRP_MONITOR.lower().endswith(("auc", "accuracy", "acc")) else "min"
    cb = [
        EarlyStopping(
            monitor=ES_MONITOR, patience=ES_PATIENCE, restore_best_weights=True,
            min_delta=ES_MIN_DELTA, mode=es_mode
        ),
        ReduceLROnPlateau(
            monitor=RLRP_MONITOR, factor=RLRP_FACTOR, patience=RLRP_PATIENCE,
            min_lr=RLRP_MIN_LR, mode=rl_mode
        )
    ]

    if sw_tr is not None:
        model.fit(
            X_tr, y_tr,
            epochs=epochs, batch_size=batch_size, verbose=0,
            sample_weight=sw_tr,
            validation_data=(X_val, y_val, sw_val_cur),
            callbacks=cb, shuffle=SHUFFLE_TRAIN
        )
    else:
        model.fit(
            X_tr, y_tr,
            epochs=epochs, batch_size=batch_size, verbose=0,
            validation_data=(X_val, y_val),
            callbacks=cb, shuffle=SHUFFLE_TRAIN,
            class_weight=class_weight
        )

    # selección de umbral por máximo capital (validación)
    y_prob_val = model.predict(X_val, verbose=0).flatten()
    ws = X_train.shape[1]
    precios_val = obtener_precios_val_rnn(
        df, ticker, usar_indicadores=usar_indicadores, window_size=ws, h=h, val_frac=VAL_FRAC
    )
    m_val = int(min(len(y_prob_val), len(precios_val)))
    if m_val <= 1:
        umbral = 0.5
    else:
        umbral = encontrar_umbral_max_capital(
            y_prob_val[:m_val], precios_val[:m_val],
            umbral_min=UMBRAL_MIN, umbral_max=UMBRAL_MAX, paso=UMBRAL_PASO,
            capital_inicial=CAPITAL_INICIAL_UM, comision=COMISION_UM,
            stop=STOP_UM, frac=FRACCION_COMPRA_UM
        )

    # evaluación en test
    from sklearn.metrics import accuracy_score, f1_score
    y_pred = (model.predict(X_test, verbose=0).flatten() >= umbral).astype(int)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)

    precios_test = obtener_precios_test_rnn(
        df, ticker, usar_indicadores=usar_indicadores, window_size=ws, h=h
    )
    return {
        "model": model, "X_test": X_test, "y_test": y_test,
        "precios_test": precios_test, "acc": acc, "f1": f1, "umbral": umbral
    }



#%% 33 — Wrappers SIN/CON

def entrenar_rnn_sin_indicadores(
        df, ticker,
        window_size=WINDOW_SIZE, h=None,
        epochs=EPOCHS, batch_size=BATCH_SIZE):
    if h is None:
        h = H_RNN
    X_train, X_test, y_train, y_test = preparar_datos_rnn_sin(
        df, ticker, window_size=window_size, h=h
    )
    return _train_and_eval_generic(
        df, ticker, X_train, X_test, y_train, y_test,
        usar_indicadores=False, w_train=None, w_val=None,
        epochs=epochs, batch_size=batch_size, h=h
    )

def entrenar_rnn_con_indicadores(
        df, ticker,
        window_size=WINDOW_SIZE, h=None,
        rule_weight=0.2, neutral_factor=0.7,
        epochs=EPOCHS, batch_size=BATCH_SIZE):
    if h is None:
        h = H_RNN
    X_train, X_test, y_train, y_test = preparar_datos_rnn_con(
        df, ticker, window_size=window_size, h=h
    )
    w_train, w_test = calcular_pesos_rnn_con(
        df, ticker, window_size=window_size, h=h,
        neutral_factor=neutral_factor, rule_weight=rule_weight
    )
    # alinear pesos con splits internos (10% val)
    n = len(X_train); i = int(n * 0.9)
    w_tr = w_train[:i]
    w_val = w_train[i: i + (len(X_train) - i)]

    return _train_and_eval_generic(
        df, ticker, X_train, X_test, y_train, y_test,
        usar_indicadores=True, w_train=w_tr, w_val=w_val,
        epochs=epochs, batch_size=batch_size, h=h
    )

#%% 34 — Loop
modelos_rnn_sin = {}
modelos_rnn_con = {}

for ticker in tickers:
    try:
        print(f"\nEntrenando RNN SIN indicadores para {ticker}...")
        modelos_rnn_sin[ticker] = entrenar_rnn_sin_indicadores(
            df_final, ticker, window_size=WINDOW_SIZE, h=H_RNN,
            epochs=EPOCHS, batch_size=BATCH_SIZE
        )

        print(f"Entrenando RNN CON indicadores para {ticker}...")
        modelos_rnn_con[ticker] = entrenar_rnn_con_indicadores(
            df_final, ticker, window_size=WINDOW_SIZE, h=H_RNN,
            rule_weight=0.2, neutral_factor=0.7,
            epochs=EPOCHS, batch_size=BATCH_SIZE
        )
    except Exception as e:
        print(f"Error entrenando RNN para {ticker}: {e}")


#%% 35
resultados_rnn = []
for ticker in tickers:
    if ticker in modelos_rnn_sin and ticker in modelos_rnn_con:
        res_sin = modelos_rnn_sin[ticker]
        res_con = modelos_rnn_con[ticker]
        resultados_rnn.append({"Ticker": ticker, "Accuracy_sin": res_sin["acc"], "F1_sin": res_sin["f1"], "Accuracy_con": res_con["acc"], "F1_con": res_con["f1"]})
if len(resultados_rnn) == 0:
    print("No hay resultados RNN.")
else:
    df_rnn_results = pd.DataFrame(resultados_rnn)
    df_rnn_results = df_rnn_results.sort_values(by="Accuracy_con", ascending=False)
    mejoran_rnn = (df_rnn_results["Accuracy_con"] > df_rnn_results["Accuracy_sin"]).sum()
    promedio_acc_sin_rnn = df_rnn_results["Accuracy_sin"].mean()
    promedio_acc_con_rnn = df_rnn_results["Accuracy_con"].mean()
    promedio_f1_sin_rnn = df_rnn_results["F1_sin"].mean()
    promedio_f1_con_rnn = df_rnn_results["F1_con"].mean()
    print("\nRESUMEN FINAL RNN")
    print(f"Empresas que mejoran con indicadores: {mejoran_rnn} / {len(df_rnn_results)}")
    print(f"Accuracy promedio SIN: {promedio_acc_sin_rnn:.4f}")
    print(f"Accuracy promedio CON: {promedio_acc_con_rnn:.4f}")
    print(f"F1 promedio SIN: {promedio_f1_sin_rnn:.4f}")
    print(f"F1 promedio CON: {promedio_f1_con_rnn:.4f}")
    print(df_rnn_results)
    try:
        df_rnn_results.to_csv("resultados_rnn_binario.csv", index=False)
        print("CSV RNN: resultados_rnn_binario.csv")
    except Exception as e:
        print(f"No se pudo guardar CSV RNN: {e}")

#%% 36
def simular_portafolio_rnn(precios, predicciones, capital_inicial=1000, comision=0.005, porcentaje_stoploss=0.15, fraccion_compra=0.5):
    capital = capital_inicial
    acciones = 0
    precio_compra = None
    valores = []
    for i in range(len(predicciones)):
        precio_actual = precios[i]
        accion = predicciones[i]
        if acciones > 0 and precio_compra is not None:
            if precio_actual < precio_compra * (1 - porcentaje_stoploss):
                capital += acciones * precio_actual * (1 - comision)
                acciones = 0
                precio_compra = None
                accion = 0
        if accion == 1 and capital >= precio_actual:
            monto = capital * fraccion_compra
            cantidad = int(monto // precio_actual)
            if cantidad > 0:
                capital -= cantidad * precio_actual * (1 + comision)
                acciones += cantidad
                precio_compra = precio_actual
        elif accion == 0 and acciones > 0:
            capital += acciones * precio_actual * (1 - comision)
            acciones = 0
            precio_compra = None
        valores.append(capital + acciones * precio_actual)
    return valores

def simular_portafolio_desde_objeto_rnn(obj_modelo):
    umbral = obj_modelo.get("umbral", 0.5)
    preds = predicciones_rnn(obj_modelo["model"], obj_modelo["X_test"], umbral=umbral)
    precios = obj_modelo["precios_test"]
    m = min(len(precios), len(preds))
    return simular_portafolio_rnn(precios[:m], preds[:m])

#%% 37
resultados_portafolio_rnn = []
store_rnn_series = {}
for ticker in tickers:
    try:
        vals_sin = simular_portafolio_desde_objeto_rnn(modelos_rnn_sin[ticker])
        vals_con = simular_portafolio_desde_objeto_rnn(modelos_rnn_con[ticker])
        resultados_portafolio_rnn.append({"Ticker": ticker, "Final_sin": vals_sin[-1], "Final_con": vals_con[-1]})
        store_rnn_series[ticker] = {"sin": vals_sin, "con": vals_con}
    except Exception as e:
        print(f"Error simulando {ticker}: {e}")
capital_inicial = 1000
if resultados_portafolio_rnn:
    df_resumen_rnn_portafolio = pd.DataFrame(resultados_portafolio_rnn)
    empresas_ganan_sin = (df_resumen_rnn_portafolio['Final_sin'] > capital_inicial).sum()
    empresas_ganan_con = (df_resumen_rnn_portafolio['Final_con'] > capital_inicial).sum()
    estrategia_mejor_con = (df_resumen_rnn_portafolio['Final_con'] > df_resumen_rnn_portafolio['Final_sin']).sum()
    promedio_final_sin = df_resumen_rnn_portafolio['Final_sin'].mean()
    promedio_final_con = df_resumen_rnn_portafolio['Final_con'].mean()
    print("\nRESUMEN PORTAFOLIO RNN")
    print(f"Empresas que ganan SIN: {empresas_ganan_sin} / {len(df_resumen_rnn_portafolio)}")
    print(f"Empresas que ganan CON: {empresas_ganan_con} / {len(df_resumen_rnn_portafolio)}")
    print(f"CON > SIN en: {estrategia_mejor_con}")
    print(f"Promedio final SIN: ${promedio_final_sin:.2f}")
    print(f"Promedio final CON: ${promedio_final_con:.2f}")
    print(df_resumen_rnn_portafolio.sort_values(by='Final_con', ascending=False))

#%% 38
carpeta = Path("graficos_rnn_portafolio")
carpeta.mkdir(exist_ok=True)
for ticker in tickers:
    if ticker in store_rnn_series:
        serie_sin = store_rnn_series[ticker]["sin"]
        serie_con = store_rnn_series[ticker]["con"]
        m = min(len(serie_sin), len(serie_con))
        y1 = serie_sin[:m]
        y2 = serie_con[:m]
        x = range(1, m + 1)
        plt.figure(figsize=(9, 4.5))
        plt.plot(x, y1, label="RNN sin indicadores")
        plt.plot(x, y2, label="RNN con indicadores")
        plt.title(f"Evolución del valor del portafolio RNN - {ticker}")
        plt.xlabel("Días (tramo de test)")
        plt.ylabel("Valor del portafolio (USD)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = carpeta / f"{ticker}_rnn_portafolio.png"
        plt.savefig(out_path, dpi=150)
        plt.show()
        plt.close()


