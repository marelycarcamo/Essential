"""Resume la ficha en números, para detectar incoherencias antes de la revisión.

Para qué sirve
--------------
Antes de pedirle a alguien que revise la ficha, conviene mirar los números: si un
requerimiento imprescindible no tiene criterio, o si las horas de los hitos no
caben en el tope, no tiene sentido gastar el tiempo de la otra persona.

Las tres condiciones que importan: ningún imprescindible ni RNF sin criterio,
horas planificadas que no superan las posibles, y ningún criterio ni hito suelto.

Uso:  python resumen_ficha.py
"""

from ficha_datos import RUTA, cargar

import os
import sys


def resumir(ficha):
    rf = ficha["rf"]
    rnf = ficha["rnf"]
    cajones = ficha["cajones"]
    criterios = ficha["criterios"]
    hitos = ficha["hitos"]

    lineas = [
        f"RF: {len(rf)} | RNF: {len(rnf)}",
        "Alcance: imprescindibles {}, deseables {}, fuera de alcance {}".format(
            len(cajones["Imprescindible"]),
            len(cajones["Deseable"]),
            len(cajones["Fuera de alcance"]),
        ),
        f"Criterios de aceptacion: {len(criterios)}",
    ]

    cubiertos = {rid for c in criterios for rid in c["cubre"]}
    exigidos = cajones["Imprescindible"] + list(rnf)
    sin_criterio = [rid for rid in exigidos if rid not in cubiertos]
    lineas.append(
        "Imprescindibles y RNF sin criterio: "
        + (", ".join(sin_criterio) if sin_criterio else "ninguno")
    )

    if ficha["disponibles"] is not None and ficha["margen"] is not None:
        tope = ficha["disponibles"] - ficha["margen"]
        total = sum(h["horas"] for h in hitos)
        lineas.append(
            f"Hitos: {len(hitos)} | Horas planificadas: {total:.1f} h de {tope:.1f} h posibles"
            f" ({ficha['disponibles']:.1f} h menos {ficha['margen']:.1f} h de margen)"
        )
    else:
        lineas.append(f"Hitos: {len(hitos)} | faltan las lineas de horas y margen")

    ids_ca = {c["id"] for c in criterios}
    probados = {cid for h in hitos for cid in h["criterios"]}
    sin_hito = sorted(ids_ca - probados)
    lineas.append(
        "Criterios que ningun hito comprueba: "
        + (", ".join(sin_hito) if sin_hito else "ninguno")
    )

    cubiertos_por_hitos = {rid for h in hitos for rid in h["cubre"]}
    imp_sin_hito = [rid for rid in cajones["Imprescindible"] if rid not in cubiertos_por_hitos]
    lineas.append(
        "Imprescindibles sin hito: "
        + (", ".join(imp_sin_hito) if imp_sin_hito else "ninguno")
    )

    sin_criterio_hito = [h["id"] for h in hitos if not h["criterios"]]
    lineas.append(
        "Hitos sin criterio: "
        + (", ".join(sin_criterio_hito) if sin_criterio_hito else "ninguno")
    )

    return "\n".join(lineas)


if __name__ == "__main__":
    if not os.path.exists(RUTA):
        sys.exit(f"No existe {RUTA}. Ejecuta el script desde la raiz del repositorio.")
    print(resumir(cargar()))
