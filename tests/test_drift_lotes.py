import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd

from bank_attrition.drift_lotes import (
    excel_a_fecha,
    leer_xlsx,
    notificar,
    simular_concept_drift,
    sumar_meses,
)
from bank_attrition.monitoring import ks_test, metricas_etiquetas, porcentaje, tasa_por_rango


def _xlsx_minimo() -> bytes:
    """Libro con una hoja 'Clientes': encabezado, texto compartido, número y celda vacía."""
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/workbook.xml",
                   f'<workbook {ns} {rns}><sheets><sheet name="Clientes" sheetId="1" r:id="rId1"/>'
                   "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml",
                   f"<sst {ns}><si><t>ID</t></si><si><t>ZONA</t></si><si><t>EDAD</t></si>"
                   "<si><t>Lima</t></si></sst>")
        z.writestr("xl/worksheets/sheet1.xml",
                   f"<worksheet {ns}><sheetData>"
                   '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
                   '<c r="C1" t="s"><v>2</v></c></row>'
                   '<row r="2"><c r="A2"><v>7</v></c><c r="B2" t="s"><v>3</v></c>'
                   '<c r="C2"><v>41.5</v></c></row>'
                   '<row r="3"><c r="A3"><v>8</v></c><c r="B3" t="s"><v>3</v></c></row>'
                   "</sheetData></worksheet>")
    return buf.getvalue()


def test_leer_xlsx_tipos_y_vacios():
    df = leer_xlsx(_xlsx_minimo())["Clientes"]
    assert list(df.columns) == ["ID", "ZONA", "EDAD"]
    assert df["ID"].tolist() == [7, 8]
    assert df["EDAD"].dtype == float and np.isnan(df.loc[1, "EDAD"])


def test_excel_a_fecha():
    assert excel_a_fecha(45658) == date(2025, 1, 1)
    assert excel_a_fecha(45597) == date(2024, 11, 1)


def test_porcentaje_y_ks():
    assert porcentaje(["Lima", "Provincia", "Provincia", "Lima"], "Provincia") == 50.0
    rng = np.random.default_rng(0)
    _, p_igual = ks_test(rng.poisson(2, 2000), rng.poisson(2, 2000))
    _, p_distinta = ks_test(rng.poisson(2, 2000), rng.poisson(4, 2000))
    assert p_igual > 0.01 and p_distinta < 0.01


def test_metricas_etiquetas():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0.1, 10)  # ordena perfecto: las dos fugas primero
    m = metricas_etiquetas(y, p)
    assert m["auc"] == 1.0 and m["tasa_real"] == 0.2
    assert m["captura_top10"] == 0.5  # top 10 % = 1 cliente de 2 fugas


def test_tasa_por_rango_con_nulos():
    t = tasa_por_rango([0, 0, 3, np.nan], [1, 0, 1, 0], [-1, 0, 2, 5], ["0", "1-2", "3-5"])
    assert t.loc["0", "tasa_real"] == 0.5 and t.loc["3-5", "tasa_real"] == 1.0
    assert t.loc["sin dato", "tasa_real"] == 0.0 and t.loc["0", "n"] == 2


class _SNSFalso:
    def __init__(self):
        self.mensajes = []

    def publish(self, **kw):
        self.mensajes.append(kw)


def test_notificar_solo_con_criticas():
    al = pd.DataFrame([
        {"codmes": 202501, "momento": "al_puntuar", "tipo": "ks_canal2", "valor": 0.3,
         "umbral": 0.01, "estado": "critico", "detalle": ""},
        {"codmes": 202501, "momento": "al_puntuar", "tipo": "psi_variable", "valor": 0.12,
         "umbral": 0.1, "estado": "alerta", "detalle": "EDAD"},
    ])
    sns = _SNSFalso()
    assert notificar(al, date(2025, 3, 1), "arn:aws:sns:us-east-2:1:t", sns)
    assert len(sns.mensajes) == 1 and "ks_canal2" in sns.mensajes[0]["Message"]
    assert "EDAD" not in sns.mensajes[0]["Message"]
    assert not notificar(al[al["estado"] == "alerta"], date(2025, 3, 1), "arn", _SNSFalso())
    assert not notificar(al, date(2025, 3, 1), None, _SNSFalso())


def test_sumar_meses():
    assert sumar_meses(202412, 3) == 202503
    assert sumar_meses(202501, -2) == 202411


def test_simular_concept_drift_mantiene_entradas_y_cambia_etiquetas():
    n = 400
    ant = np.array([0.0] * 200 + [8.0] * 200)
    cli = pd.DataFrame({"ID": np.arange(n), "CODMES": 202412, "ANTIGUEDAD": ant})
    req = pd.DataFrame({"ID": [0, 1], "CODMES": [202412, 202410], "DICTAMEN": ["NO PROCEDE"] * 2})
    etq = pd.DataFrame({"ID": np.arange(n), "CODMES": 202412,
                        "ATTRITION": np.r_[np.ones(200), np.zeros(200)].astype(int),
                        "FECHA_DISPONIBLE": date(2025, 2, 1)})
    ant_cfg = {"variable": "ANTIGUEDAD", "cortes": [-1, 0, 2, 5, 100],
               "etiquetas": ["0", "1-2", "3-5", "6+"]}
    scfg = {"base": 202412, "meses": [202503], "tasa_fuga": {"0": 0.0, "6+": 1.0},
            "offset_id": 1000, "semilla": 0}
    t, meses = simular_concept_drift(
        {"Clientes": cli, "Requerimientos": req, "Etiquetas": etq}, scfg, ant_cfg, "ID")
    assert meses == [202503]
    sim = t["Clientes"][t["Clientes"]["CODMES"] == 202503]
    assert sim["ID"].min() == 1000 and sim["ANTIGUEDAD"].tolist() == ant.tolist()
    r = t["Requerimientos"][t["Requerimientos"]["ID"] >= 1000]
    assert sorted(r["CODMES"]) == [202501, 202503]  # corridos 3 meses
    e = t["Etiquetas"][t["Etiquetas"]["CODMES"] == 202503]
    assert e["ATTRITION"].head(200).sum() == 0 and e["ATTRITION"].tail(200).sum() == 200
    assert (e["FECHA_DISPONIBLE"] == date(2025, 5, 1)).all()
