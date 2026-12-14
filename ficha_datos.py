"""Lee la ficha de diseño funcional y la convierte en datos (Bloque 34).

Por qué existe este módulo
--------------------------
Los verificadores del Bloque 34 necesitan mirar la ficha de varias formas: contar
requerimientos, saber qué criterio cubre qué, cuántas horas suman los hitos. Si
cada script volviera a partir el Markdown con sus propias expresiones regulares,
tres scripts podrían leer la misma ficha de tres maneras distintas y el resultado
dependería de cuál corriera primero. Acá se interpreta **una vez**, y todos leen
el mismo diccionario.

Uso:  from ficha_datos import RUTA, cargar
"""

import re

RUTA = "docs/ficha_diseno_funcional.md"

PATRON_SECCION = re.compile(r"(?m)^## (\d)\.")


def leer_texto(ruta=RUTA):
    """Devuelve el contenido completo de la ficha."""

    with open(ruta, encoding="utf-8") as archivo:
        return archivo.read()


def dividir_secciones(texto):
    """Devuelve {numero: cuerpo} de las secciones '## N.' de la ficha."""

    cortes = list(PATRON_SECCION.finditer(texto))
    secciones = {}
    for i, corte in enumerate(cortes):
        numero = int(corte.group(1))
        inicio = corte.end()
        fin = cortes[i + 1].start() if i + 1 < len(cortes) else len(texto)
        secciones[numero] = texto[inicio:fin].strip()
    return secciones


def _requerimientos(seccion):
    rf = dict(re.findall(r"(?m)^- (RF-\d{2}): (.+)$", seccion))
    rnf = dict(re.findall(r"(?m)^- (RNF-\d{2}): (.+)$", seccion))
    return rf, rnf


def _cajones(seccion):
    cajones = {}
    for nombre in ("Imprescindible", "Deseable", "Fuera de alcance"):
        m = re.search(rf"(?m)^{nombre}:\s*(.*)$", seccion)
        cajones[nombre] = re.findall(r"RF-\d{2}", m.group(1)) if m else []
    return cajones


def _criterios(seccion):
    criterios = []
    for linea in seccion.splitlines():
        m = re.match(r"^- (CA-\d{2}) \(([^)]*)\):\s*(.+)$", linea.strip())
        if not m:
            continue
        criterios.append(
            {
                "id": m.group(1),
                "texto": m.group(3),
                "cubre": re.findall(r"(?:RF|RNF)-\d{2}", m.group(2)),
            }
        )
    return criterios


def _hitos(seccion):
    hitos = []
    for linea in seccion.splitlines():
        m = re.match(r"^- (H\d+) \(([\d.]+) h\):\s*(.+)$", linea.strip())
        if not m:
            continue
        resto = m.group(3)
        cubre = re.search(r"Cubre:\s*([^.]*)", resto)
        comprueba = re.search(r"Se comprueba con:\s*(.*)$", resto)
        hitos.append(
            {
                "id": m.group(1),
                "horas": float(m.group(2)),
                "texto": resto,
                "cubre": re.findall(r"(?:RF|RNF)-\d{2}", cubre.group(1)) if cubre else [],
                "criterios": re.findall(r"CA-\d{2}", comprueba.group(1)) if comprueba else [],
            }
        )
    return hitos


def _horas(seccion):
    disponibles = re.search(r"(?m)^Horas disponibles:\s*([\d.]+)\s*h", seccion)
    margen = re.search(r"(?m)^Margen de imprevistos:\s*([\d.]+)\s*h", seccion)
    return (
        float(disponibles.group(1)) if disponibles else None,
        float(margen.group(1)) if margen else None,
    )


def cargar(ruta=RUTA):
    """Devuelve la ficha interpretada, lista para que la usen los verificadores."""

    secciones = dividir_secciones(leer_texto(ruta))
    rf, rnf = _requerimientos(secciones.get(2, ""))
    disponibles, margen = _horas(secciones.get(5, ""))

    return {
        "texto1": secciones.get(1, ""),
        "texto2": secciones.get(2, ""),
        "texto3": secciones.get(3, ""),
        "texto4": secciones.get(4, ""),
        "texto5": secciones.get(5, ""),
        "rf": rf,
        "rnf": rnf,
        "cajones": _cajones(secciones.get(2, "")),
        "criterios": _criterios(secciones.get(4, "")),
        "hitos": _hitos(secciones.get(5, "")),
        "disponibles": disponibles,
        "margen": margen,
    }
