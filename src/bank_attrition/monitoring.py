"""Data drift: PSI por variable y sobre el score, con semáforo."""

import numpy as np
import pandas as pd

EPS = 1e-6


def psi_numeric(expected, actual, bins: int = 10) -> float:
    """PSI con cortes por cuantiles de la población de referencia (expected)."""
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(cuts) < 2:  # variable constante en la referencia
        return 0.0
    cuts[0], cuts[-1] = -np.inf, np.inf
    e = np.histogram(expected, cuts)[0] / len(expected) + EPS
    a = np.histogram(actual, cuts)[0] / len(actual) + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected, actual) -> float:
    e = pd.Series(expected).fillna("MISSING").value_counts(normalize=True)
    a = pd.Series(actual).fillna("MISSING").value_counts(normalize=True)
    cats = e.index.union(a.index)
    e, a = e.reindex(cats, fill_value=0) + EPS, a.reindex(cats, fill_value=0) + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def semaforo(psi: float, alerta: float = 0.10, critico: float = 0.25) -> str:
    if psi < alerta:
        return "estable"
    return "alerta" if psi < critico else "critico"


def drift_report(
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    cols: list,
    bins: int = 10,
    alerta: float = 0.10,
    critico: float = 0.25,
) -> pd.DataFrame:
    filas = []
    for c in cols:
        if pd.api.types.is_numeric_dtype(ref[c]):
            psi = psi_numeric(ref[c], cur[c], bins)
        else:
            psi = psi_categorical(ref[c], cur[c])
        filas.append(
            {"variable": c, "psi": psi, "estado": semaforo(psi, alerta, critico)}
        )
    return pd.DataFrame(filas).sort_values("psi", ascending=False, ignore_index=True)


# --- Monitoreo con etiquetas y pruebas de entrada específicas ---------------


def ks_test(ref, cur) -> tuple[float, float]:
    """Kolmogórov-Smirnov de dos muestras: (estadístico, p-valor)."""
    from scipy.stats import ks_2samp

    res = ks_2samp(pd.Series(ref).dropna(), pd.Series(cur).dropna())
    return float(res.statistic), float(res.pvalue)


def porcentaje(serie, valor) -> float:
    """Porcentaje (0–100) de filas iguales a `valor`."""
    return float(100 * (pd.Series(serie) == valor).mean())


def metricas_etiquetas(y, prob, top: float = 0.10) -> dict:
    """Desempeño con etiquetas reales: tasa observada, prob. media, AUC y captura del top."""
    from sklearn.metrics import roc_auc_score

    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(prob, dtype=float)})
    df = df.dropna().sort_values("p", ascending=False, ignore_index=True)
    k = max(1, int(round(len(df) * top)))
    fugas = df["y"].sum()
    return {
        "n_etiquetas": len(df),
        "tasa_real": float(df["y"].mean()),
        "prob_media": float(df["p"].mean()),
        "auc": float(roc_auc_score(df["y"], df["p"])) if df["y"].nunique() == 2 else float("nan"),
        "captura_top10": float(df["y"].head(k).sum() / fugas) if fugas else float("nan"),
    }


def tasa_por_rango(valores, y, cortes: list, etiquetas: list) -> pd.DataFrame:
    """Tasa de fuga observada y n por rango de una variable (los nulos van a 'sin dato')."""
    rango = pd.cut(pd.Series(valores, dtype=float), cortes, labels=etiquetas)
    rango = rango.cat.add_categories("sin dato").fillna("sin dato")
    g = pd.Series(np.asarray(y, dtype=float), index=rango.index).groupby(rango, observed=False)
    return pd.DataFrame({"tasa_real": g.mean(), "n": g.size()})
