"""Prueba del monitor con los lotes sintéticos de drift (Guia_drift_attrition.docx).

Puntúa cada mes de los lotes con el modelo del Registry (fijo) y genera dos tipos de alertas:

- **Al puntuar** (sin etiquetas): PSI de cada variable y del score contra la referencia
  (sep–nov 2024), cambio en puntos porcentuales del % de clientes de provincia y prueba KS
  sobre los accesos al canal 2.
- **Con etiquetas**: solo usa las etiquetas cuya FECHA_DISPONIBLE es anterior o igual a la fecha
  de evaluación. Compara AUC, captura del top 10 % y la tasa de fuga por rango de antigüedad
  contra el mes de control (dic 2024), además de la prob. media frente a la tasa observada.

El lote 3 (mar–abr 2025, concept drift) no se publicó. Con --simular-concept-drift se generan
esos meses a partir de dic 2024: mismas entradas (clientes y requerimientos copiados con otro ID y
corridos en el tiempo) y etiquetas con otra relación entre antigüedad y fuga. Es una simulación
propia, marcada como tal en S3 y MLflow.

Uso: python -m bank_attrition.drift_lotes --fecha-evaluacion 2025-05-01
     python -m bank_attrition.drift_lotes --fecha-evaluacion 2025-06-01 --simular-concept-drift
"""

import argparse
import io
import logging
import os
import re
import zipfile
from datetime import date, timedelta
from xml.etree import ElementTree as ET

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

from bank_attrition import data
from bank_attrition.batch import score
from bank_attrition.features import build_features, load_config
from bank_attrition.monitoring import (
    drift_report,
    ks_test,
    metricas_etiquetas,
    porcentaje,
    psi_numeric,
    semaforo,
    tasa_por_rango,
)

logger = logging.getLogger(__name__)
_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_EXCEL_EPOCH = date(1899, 12, 30)


# --- Lectura de los libros Excel (solo biblioteca estándar, sin openpyxl) ----


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def _valor(texto: str):
    try:
        num = float(texto)
    except (TypeError, ValueError):
        return texto
    return int(num) if num.is_integer() else num


def leer_xlsx(payload: bytes) -> dict[str, pd.DataFrame]:
    """Devuelve {hoja: DataFrame} usando la primera fila como encabezado."""
    z = zipfile.ZipFile(io.BytesIO(payload))
    compartidas = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            compartidas.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    rels = {
        r.get("Id"): r.get("Target")
        for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    }
    hojas = {}
    for hoja in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", _NS):
        destino = rels[hoja.get(f"{{{_NS['r']}}}id")].lstrip("/")
        ruta = destino if destino.startswith("xl/") else f"xl/{destino}"
        filas = []
        for fila in ET.fromstring(z.read(ruta)).iter(f"{{{_NS['m']}}}row"):
            celdas = {}
            for c in fila.findall("m:c", _NS):
                v = c.find("m:v", _NS)
                if c.get("t") == "s":
                    celdas[_col(c.get("r"))] = compartidas[int(v.text)]
                elif c.get("t") == "inlineStr":
                    celdas[_col(c.get("r"))] = "".join(
                        t.text or "" for t in c.iter(f"{{{_NS['m']}}}t")
                    )
                elif v is not None:
                    celdas[_col(c.get("r"))] = _valor(v.text)
            if celdas:
                filas.append([celdas.get(i) for i in range(max(celdas) + 1)])
        if filas:
            ancho = len(filas[0])
            cuerpo = [(f + [None] * ancho)[:ancho] for f in filas[1:]]
            # Ida y vuelta por CSV: mismos tipos que al leer los CSV originales de Kaggle
            tmp = pd.DataFrame(cuerpo, columns=filas[0]).to_csv(index=False)
            hojas[hoja.get("name")] = pd.read_csv(io.StringIO(tmp))
    return hojas


def excel_a_fecha(serial) -> date:
    """Convierte una fecha serial de Excel (p. ej. 45658) a date (2025-01-01)."""
    return _EXCEL_EPOCH + timedelta(days=int(serial))


def cargar_lotes(cfg_lotes: dict) -> tuple[dict, list]:
    """Concatena Clientes, Requerimientos y Etiquetas de todos los lotes."""
    partes = {"Clientes": [], "Requerimientos": [], "Etiquetas": []}
    procedencia = []
    for archivo in cfg_lotes["archivos"]:
        payload, info = data.read_bytes(data.join(cfg_lotes["raw_path"], archivo))
        procedencia.append(info)
        for nombre, df in leer_xlsx(payload).items():
            if nombre in partes:
                partes[nombre].append(df)
    tablas = {k: pd.concat(v, ignore_index=True) for k, v in partes.items()}
    tablas["Requerimientos"] = tablas["Requerimientos"].drop_duplicates()
    etq = tablas["Etiquetas"]
    etq["FECHA_DISPONIBLE"] = etq["FECHA_DISPONIBLE"].map(excel_a_fecha)
    return tablas, procedencia


# --- Simulación de concept drift -------------------------------------------


def sumar_meses(codmes: int, k: int) -> int:
    """Suma k meses a un CODMES yyyymm (k puede ser negativo)."""
    anio, mes = divmod(int(codmes), 100)
    total = anio * 12 + mes - 1 + k
    return (total // 12) * 100 + total % 12 + 1


def simular_concept_drift(tablas: dict, scfg: dict, ant: dict, idc: str) -> tuple[dict, list]:
    """Agrega meses simulados con las entradas del mes base y otra relación antigüedad–fuga.

    - Clientes y requerimientos del mes base se copian con un ID nuevo y se corren en el tiempo,
      así las features (y el PSI) quedan como en el mes base: no hay drift en las entradas.
    - Las etiquetas parten de las reales del mes base; en los rangos de `tasa_fuga` se reemplazan
      por Bernoulli(tasa), lo que cambia la relación entre antigüedad y fuga (concept drift).
    - FECHA_DISPONIBLE = primer día de mes + 2, como en los lotes publicados.
    """
    rng = np.random.default_rng(scfg["semilla"])
    cli, req, etq = tablas["Clientes"], tablas["Requerimientos"], tablas["Etiquetas"]
    base = scfg["base"]
    cli_b = cli[cli["CODMES"] == base]
    ids_b = cli_b[idc].to_numpy()
    req_b = req[req[idc].isin(ids_b)]
    y_b = etq[etq["CODMES"] == base].set_index(idc)["ATTRITION"].reindex(ids_b).to_numpy()
    rango = pd.cut(cli_b[ant["variable"]], ant["cortes"], labels=ant["etiquetas"]).astype(str)

    nuevos = {"Clientes": [cli], "Requerimientos": [req], "Etiquetas": [etq]}
    a, m = divmod(base, 100)
    for i, mes in enumerate(scfg["meses"], start=1):
        k = (mes // 100 - a) * 12 + mes % 100 - m
        offset = scfg["offset_id"] * i
        c = cli_b.assign(CODMES=mes)
        c[idc] = c[idc] + offset
        r = req_b.assign(CODMES=req_b["CODMES"].map(lambda x, k=k: sumar_meses(x, k)))
        r[idc] = r[idc] + offset
        y = y_b.astype(float).copy()
        for rg, tasa in scfg["tasa_fuga"].items():
            mask = (rango == str(rg)).to_numpy()
            y[mask] = rng.random(mask.sum()) < tasa
        disp = sumar_meses(mes, 2)
        nuevos["Clientes"].append(c)
        nuevos["Requerimientos"].append(r)
        nuevos["Etiquetas"].append(pd.DataFrame({
            idc: ids_b + offset, "CODMES": mes, "ATTRITION": y.astype(int),
            "FECHA_DISPONIBLE": date(disp // 100, disp % 100, 1),
        }))
    return {k: pd.concat(v, ignore_index=True) for k, v in nuevos.items()}, list(scfg["meses"])


# --- Evaluación --------------------------------------------------------------


def _alerta(alertas, mes, momento, tipo, valor, umbral, estado, detalle=""):
    alertas.append(
        {
            "codmes": mes,
            "momento": momento,
            "tipo": tipo,
            "valor": round(float(valor), 4),
            "umbral": umbral,
            "estado": estado,
            "detalle": detalle,
        }
    )


def evaluar(tablas: dict, cfg: dict, model, fecha_evaluacion: date, simulados=()) -> dict:
    """Calcula el resumen mensual, el PSI por variable, la tasa por antigüedad y las alertas."""
    fcfg, lcfg, mon = cfg["features"], cfg["drift_lotes"], cfg["monitoring"]
    idc = cfg["data"]["id_col"]
    cli, req, etq = tablas["Clientes"], tablas["Requerimientos"], tablas["Etiquetas"]

    meses = sorted(int(m) for m in cli["CODMES"].unique())
    X, ids, prob, base = {}, {}, {}, {}
    for m in meses:
        cli_m = cli[cli["CODMES"] == m]
        feats = build_features(cli_m, req, m, fcfg, idc)
        Xm = feats.drop(columns=[idc])
        num = Xm.select_dtypes(include="number").columns
        X[m] = Xm.astype({c: "float64" for c in num})
        ids[m] = feats[idc].to_numpy()
        prob[m] = score(model, X[m])
        base[m] = cli_m.set_index(idc).reindex(ids[m])

    ref = [m for m in lcfg["referencia"] if m in X]
    X_ref = pd.concat([X[m] for m in ref])
    p_ref = pd.concat([prob[m] for m in ref])
    prov, canal2 = lcfg["provincia"], lcfg["canal2"]
    pct_prov_ref = porcentaje(pd.concat([base[m][prov["variable"]] for m in ref]), prov["valor"])

    # Etiquetas disponibles a la fecha de evaluación
    etq_ok = etq[etq["FECHA_DISPONIBLE"] <= fecha_evaluacion]
    ant = lcfg["antiguedad"]

    resumen, psi_vars, tasas, alertas = [], [], [], []
    for m in meses:
        rep = drift_report(
            X_ref, X[m], list(X[m].columns), mon["bins"], mon["psi_alerta"], mon["psi_critico"]
        )
        psi_vars.append(rep.assign(codmes=m))
        psi_score = psi_numeric(p_ref, prob[m], mon["bins"])
        pct_prov = porcentaje(base[m][prov["variable"]], prov["valor"])
        ks_stat, ks_p = ks_test(X_ref[canal2], X[m][canal2])
        fila = {
            "codmes": m,
            "rol": "referencia" if m in ref else (
                "control" if m == lcfg["control"] else ("simulado" if m in simulados else "monitoreo")
            ),
            "n_clientes": len(ids[m]),
            "pct_provincia": round(pct_prov, 2),
            "delta_provincia_pp": round(pct_prov - pct_prov_ref, 2),
            "psi_canal2": round(float(rep.set_index("variable").loc[canal2, "psi"]), 4),
            "ks_canal2": round(ks_stat, 4),
            "ks_canal2_pvalor": ks_p,
            "psi_score": round(psi_score, 4),
            "estado_score": semaforo(psi_score, mon["psi_alerta"], mon["psi_critico"]),
            "n_vars_alerta": int((rep["estado"] == "alerta").sum()),
            "n_vars_critico": int((rep["estado"] == "critico").sum()),
            "prob_media": round(float(prob[m].mean()), 4),
        }

        if m not in ref:  # alertas al puntuar
            momento = "al_puntuar"
            if abs(fila["delta_provincia_pp"]) >= prov["umbral_pp"]:
                _alerta(alertas, m, momento, "pct_provincia_pp", fila["delta_provincia_pp"],
                        prov["umbral_pp"], "critico",
                        f"{pct_prov:.1f} % vs {pct_prov_ref:.1f} % en la referencia")
            if ks_p < lcfg["ks_pvalor"]:
                _alerta(alertas, m, momento, "ks_canal2", ks_stat, lcfg["ks_pvalor"],
                        "critico", f"p-valor {ks_p:.2g}")
            for _, v in rep[rep["estado"] != "estable"].iterrows():
                _alerta(alertas, m, momento, "psi_variable", v["psi"],
                        mon["psi_alerta"], v["estado"], v["variable"])
            if fila["estado_score"] != "estable":
                _alerta(alertas, m, momento, "psi_score", psi_score, mon["psi_alerta"],
                        fila["estado_score"])

        y = etq_ok[etq_ok["CODMES"] == m].set_index(idc)["ATTRITION"].reindex(ids[m])
        if y.notna().any():
            met = metricas_etiquetas(y.to_numpy(), prob[m].to_numpy())
            fila.update({k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()})
            t = tasa_por_rango(base[m][ant["variable"]].to_numpy(), y.to_numpy(),
                               ant["cortes"], ant["etiquetas"])
            tasas.append(t.assign(codmes=m, rango=t.index.astype(str)).reset_index(drop=True))
        resumen.append(fila)

    resumen = pd.DataFrame(resumen)
    tasas = pd.concat(tasas, ignore_index=True) if tasas else pd.DataFrame()

    # Alertas con etiquetas: se comparan contra el mes de control
    ctrl = lcfg["control"]
    con_etq = resumen.dropna(subset=["auc"]) if "auc" in resumen else resumen.iloc[0:0]
    if ctrl in set(con_etq["codmes"]):
        c = con_etq.set_index("codmes").loc[ctrl]
        # Solo rangos con datos suficientes en ambos meses (evita alarmas por pocos clientes)
        validos = tasas[(tasas["n"] >= ant["min_n"]) & (tasas["rango"] != "sin dato")]
        t_ctrl = validos[validos["codmes"] == ctrl].set_index("rango")["tasa_real"]
        for _, f in con_etq[con_etq["codmes"] > ctrl].iterrows():
            m, momento = int(f["codmes"]), "con_etiquetas"
            if c["auc"] - f["auc"] > lcfg["caida_auc"]:
                _alerta(alertas, m, momento, "caida_auc", f["auc"] - c["auc"],
                        -lcfg["caida_auc"], "critico", f"AUC {f['auc']:.3f} vs {c['auc']:.3f}")
            if f["captura_top10"] < c["captura_top10"] * (1 - lcfg["caida_captura_rel"]):
                _alerta(alertas, m, momento, "caida_captura_top10", f["captura_top10"],
                        round(c["captura_top10"] * (1 - lcfg["caida_captura_rel"]), 4), "critico",
                        f"{f['captura_top10']:.1%} vs {c['captura_top10']:.1%}")
            t_m = validos[validos["codmes"] == m].set_index("rango")["tasa_real"]
            for rango, delta in ((t_m - t_ctrl) * 100).dropna().items():
                if abs(delta) >= ant["umbral_pp"]:
                    _alerta(alertas, m, momento, "tasa_antiguedad_pp", delta, ant["umbral_pp"],
                            "critico", f"rango {rango}: {t_m[rango]:.1%} vs {t_ctrl[rango]:.1%}")

    alertas = pd.DataFrame(
        alertas, columns=["codmes", "momento", "tipo", "valor", "umbral", "estado", "detalle"]
    )
    return {
        "resumen": resumen,
        "psi_variables": pd.concat(psi_vars, ignore_index=True),
        "tasa_antiguedad": tasas,
        "alertas": alertas,
    }


def notificar(alertas: pd.DataFrame, fecha: date, topic_arn: str | None, client=None,
              simulacion: bool = False) -> bool:
    """Publica en SNS un resumen de las alertas críticas. No hace nada sin topic o sin críticas."""
    criticas = alertas[alertas["estado"] == "critico"]
    for _, a in criticas.iterrows():  # una línea por alerta para el metric filter de CloudWatch
        logger.warning("ALERTA_DRIFT codmes=%s tipo=%s valor=%s %s",
                       a["codmes"], a["tipo"], a["valor"], a["detalle"])
    if not topic_arn or criticas.empty:
        return False
    if client is None:
        import boto3

        client = boto3.client("sns")
    lineas = [f"- {a.codmes} [{a.momento}] {a.tipo} = {a.valor} {a.detalle}".rstrip()
              for a in criticas.itertuples()]
    client.publish(
        TopicArn=topic_arn,
        Subject=f"[bank-attrition]{' [SIMULACIÓN]' if simulacion else ''} "
                f"{len(criticas)} alertas críticas de drift ({fecha})",
        Message="Monitoreo de drift – alertas críticas\n\n" + "\n".join(lineas),
    )
    return True


def run(config_path: str = "config/config.yaml", fecha_evaluacion: str | None = None,
        alias: str | None = None, simular: bool = False) -> dict:
    load_dotenv()
    cfg = load_config(config_path)
    lcfg = cfg["drift_lotes"]
    fecha = date.fromisoformat(fecha_evaluacion) if fecha_evaluacion else date.today()
    model_name = cfg["mlflow"]["model_name"]
    alias = alias or cfg["batch"]["model_alias"]
    version = MlflowClient().get_model_version_by_alias(model_name, alias).version
    model = mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")

    tablas, procedencia = cargar_lotes(lcfg)
    simulados = []
    if simular:
        tablas, simulados = simular_concept_drift(
            tablas, lcfg["simulacion_concept_drift"], lcfg["antiguedad"], cfg["data"]["id_col"]
        )
    res = evaluar(tablas, cfg, model, fecha, simulados)

    sufijo = "_simulacion_concept_drift" if simular else ""
    destino = data.join(lcfg["output_path"], fecha.isoformat() + sufijo)
    uris = {k: data.write_csv(df, data.join(destino, f"{k}.csv"))["uri"]
            for k, df in res.items() if not df.empty}

    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "utec-bank-attrition"))
    tags = {
        "pipeline": "drift_lotes",
        "model_version": version,
        "fecha_evaluacion": fecha.isoformat(),
        "data_path": ";".join(p["uri"] for p in procedencia),
        "data_sha256": ";".join(p["sha256"] for p in procedencia),
        "data_s3_version_id": ";".join(str(p["version_id"]) for p in procedencia),
        "output_path": destino,
        "simulacion": "concept_drift" if simular else "no",
    }
    with mlflow.start_run(run_name=f"drift_lotes_{fecha.isoformat()}{sufijo}", tags=tags):
        mlflow.log_params({"model_name": model_name, "alias": alias,
                           "referencia": lcfg["referencia"], "control": lcfg["control"]})
        metricas = ["psi_score", "delta_provincia_pp", "psi_canal2", "ks_canal2",
                    "n_vars_alerta", "n_vars_critico", "prob_media", "tasa_real", "auc",
                    "captura_top10"]
        for _, f in res["resumen"].iterrows():
            mlflow.log_metrics({k: float(f[k]) for k in metricas if k in f and pd.notna(f[k])},
                               step=int(f["codmes"]))
        al = res["alertas"]
        mlflow.log_metrics({
            "alertas_al_puntuar": int(((al["momento"] == "al_puntuar") & (al["estado"] == "critico")).sum()),
            "alertas_con_etiquetas": int((al["momento"] == "con_etiquetas").sum()),
        })
        for k, df in res.items():
            if not df.empty:
                mlflow.log_text(df.to_csv(index=False), f"drift_lotes/{k}.csv")

    enviado = notificar(res["alertas"], fecha, os.getenv("ALERTAS_SNS_TOPIC_ARN"),
                        simulacion=simular)
    pd.set_option("display.width", 200)
    cols = [c for c in ["codmes", "rol", "pct_provincia", "delta_provincia_pp", "psi_canal2",
                        "psi_score", "n_vars_critico", "prob_media", "tasa_real", "auc",
                        "captura_top10"] if c in res["resumen"]]
    print(res["resumen"][cols].to_string(index=False))
    print(f"\nAlertas críticas: {int((res['alertas']['estado'] == 'critico').sum())} "
          f"| SNS: {'enviado' if enviado else 'no enviado'} | Salida: {destino}")
    return {"output_path": destino, "uris": uris, "sns": enviado}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--fecha-evaluacion", help="YYYY-MM-DD; solo usa etiquetas disponibles hasta esa fecha")
    ap.add_argument("--alias", help="alias del modelo en el Registry (por defecto, el del batch)")
    ap.add_argument("--simular-concept-drift", action="store_true",
                    help="agrega mar–abr 2025 simulados (el lote 3 no se publicó)")
    a = ap.parse_args()
    run(a.config, a.fecha_evaluacion, a.alias, a.simular_concept_drift)
