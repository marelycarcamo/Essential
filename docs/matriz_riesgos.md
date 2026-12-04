# Matriz de riesgos del sistema RAG

> **Documento generado.** Se arma desde `RIESGOS` en `matriz_riesgos.py`;
> no se edita a mano. Para actualizarlo:
> `.venv/Scripts/python.exe matriz_riesgos.py --escribir-docs`.
>
> Puntaje = probabilidad × impacto (escala 1–5). Umbrales: CRITICO ≥ 15, ALTO ≥ 9, MEDIO ≥ 4, BAJO ≥ 0.

| # | Riesgo | Prob. | Impacto | Puntaje | Categoría | Mitigación (mecanismo y bloque) | Supervisión humana |
|---:|---|---:|---:|---:|---|---|---|
| 1 | Fuga de datos personales en los logs (la pregunta del usuario o el contenido de un documento quedan en texto plano) | 3 | 5 | 15 | CRITICO | El logging registra longitud y huella de la pregunta, y la fuente del documento, nunca su texto; test_3 del Gate lo verifica con un correo señuelo (Bloque 31) | Revisión humana del archivo de logs antes de cada entrega, además de la prueba automática del criterio |
| 2 | Inyección de prompt a través de un documento indexado (texto escrito por terceros dentro del corpus) | 3 | 4 | 12 | ALTO | Filtro de patrones sobre cada documento recuperado + corte a RESPUESTA_SIN_CONTEXTO si no queda contexto limpio, y prompt v2 que declara el contexto como material no ejecutable (Bloque 31) | Revisión humana de los eventos documento_descartado_por_inyeccion en la traza antes de indexar un corpus nuevo |
| 3 | Respuesta sin cita o con una cita que apunta a un fragmento que no existe (alucinación de formato) | 3 | 4 | 12 | ALTO | verificar_citas compara cada [n] de la respuesta con el mapa real de fragmentos y devuelve los problemas sin bloquear (Bloque 26); test_2 del Gate exige que la respuesta nombre su fuente | Revisión humana de las respuestas con problemas_citas no vacío antes de publicar material generado |
| 4 | Índice desactualizado respecto del código: responde con documentación que ya no corresponde | 4 | 3 | 12 | ALTO | El modelo de embeddings y los parámetros de partición quedan en la metadata de la colección y se verifican al abrir el índice; la actualización es incremental por ids predecibles (Bloques 24 y 25) | Revisión humana del diff de fuentes del corpus antes de reindexar en producción |
| 5 | Despliegue de una versión de prompt sin validar a todas las respuestas siguientes | 2 | 5 | 10 | ALTO | Registro de versiones con huella, autor, nota y modelo probado; la respuesta registra la huella del prompt que la generó (Bloque 32) | Grafo de supervisión con interrupt() y Command: la versión no se activa sin aprobación humana explícita (Bloque 32) |
| 6 | Caída del proveedor de embeddings (Gemini) deja el RAG sin recuperación, porque DeepSeek no ofrece ese endpoint | 3 | 3 | 9 | ALTO | verificar_indice al arrancar corta con un mensaje claro en vez de responder sin contexto; el costo del fallo es visible, no silencioso (Bloque 24) | Alerta al operador; sin índice verificado el servicio no responde |
| 7 | Costo descontrolado por consultas repetidas o por un k demasiado alto | 2 | 2 | 4 | MEDIO | Registro de costo por consulta con tarifas por componente y techo de k medido con precisión y recall (Bloques 27 y 28) | — |

**7 riesgos registrados, 6 ALTO o CRÍTICO.** Toda fila ALTO o CRÍTICO nombra el punto de supervisión humana que la frena antes de que ocurra.
