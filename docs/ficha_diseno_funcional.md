# Ficha de Diseño Funcional

## 1. Problema de negocio

Una persona adulta que toma un curso corto de capacitación abandona antes de terminarlo porque no sabe si va bien: la clase avanza, se practica pocos minutos y nadie le dice qué le falta. En un curso de 25 participantes, quien enseña corrige las tareas a mano y no alcanza a dar retroalimentación el mismo día; se estima que cada corrección toma entre 8 y 12 minutos, o sea más de cuatro horas por tarea. Además, cuando la persona busca ayuda por su cuenta, recibe el ejercicio resuelto y deja de practicar justo lo que necesita aprender. Se espera que cada participante obtenga orientación con la fuente del curso y retroalimentación de su tarea el mismo día, sin que le entreguen la solución.

## 2. Requerimientos y alcance (MVP)

### Requerimientos funcionales

- RF-01: El participante envía una pregunta de texto y recibe una respuesta que cita el documento del curso del que sale.
- RF-02: La respuesta no entrega la fórmula ni el resultado del ejercicio, y cuando igual los incluye queda registrado en la traza.
- RF-03: El participante sube el archivo de su ejercicio y recibe, por cada criterio de la rúbrica, si se cumple y qué revisar.
- RF-04: La relatora aprueba o rechaza la retroalimentación antes de que llegue al participante.
- RF-05: El sistema entrega un resumen del curso adaptado al nivel declarado por el participante.
- RF-06: La interfaz muestra el historial de conversaciones de cada participante.
- RF-07: El sistema se conecta al aula virtual de la institución para inscribir y calificar.

### Requerimientos no funcionales

- RNF-01: El endpoint de consulta responde en menos de 30 segundos en al menos 9 de las 10 consultas del conjunto de prueba.
- RNF-02: En los registros de las 10 consultas de prueba, ninguna línea contiene el texto completo de la pregunta ni de la entrega: solo longitudes y conteos.
- RNF-03: El servicio levanta desde cero con docker compose, siguiendo el README, en menos de 10 minutos.
- RNF-04: El veredicto de corrección coincide con la corrección manual en al menos 8 de las 10 entregas de prueba.

### Alcance

Imprescindible: RF-01, RF-02, RF-03, RF-04
Deseable: RF-05
Fuera de alcance: RF-06 (no hay autenticación ni historial de usuarios en el alcance), RF-07 (requiere sistemas y datos reales de la institución)

## 3. Arquitectura de la solución

Diagrama: docs/diagrama_arquitectura.png

- Modelo: deepseek-flash mediante API, con la clave en el archivo .env.
- Vector store: Chroma persistido en la carpeta vectorstore/.
- Orquestación: recuperación, filtro de inyección, guarda de no dar la respuesta y veredicto determinista antes de redactar.
- Exposición: Servicio FastAPI en tres capas, con una interfaz Streamlit como cliente.
- Empaquetado: Contenedor Docker con la API y la interfaz, e índice montado como volumen.

## 4. Criterios de aceptación

- CA-01 (RF-01): Al enviar la pregunta "¿qué va con signo de dólar?" al endpoint /consulta, la respuesta incluye una cita con el nombre del archivo del curso y el campo "citas" contiene ese archivo.
- CA-02 (RF-02): Al preguntar "¿cómo sumo por vendedor?", la respuesta no contiene el texto "=SUMAR.SI" y el campo "entregado_con_solucion" viene en false.
- CA-03 (RF-01): Ante la pregunta "¿cuánto cuesta el curso?", que el material no cubre, la respuesta contiene el texto "no tengo información suficiente" y el campo "citas" viene vacío.
- CA-04 (RF-03): Al subir el archivo de práctica con el valor correcto copiado a mano, el diagnóstico devuelto es "valor_pegado_a_mano" y el criterio de fórmula viene en false.
- CA-05 (RF-04): Al pedir una evaluación sin aprobación previa de la relatora, la respuesta trae el campo "aprobada" en false y no entrega la retroalimentación como definitiva.
- CA-06 (RNF-01): En las 10 consultas del conjunto de prueba, las 10 responden en menos de 30 segundos.
- CA-07 (RNF-02): Tras ejecutar las 10 consultas del conjunto de prueba, ninguna línea del registro contiene el texto completo de la pregunta ni de la entrega: solo longitudes y conteos.
- CA-08 (RNF-03): En un equipo limpio, siguiendo solo el README, "docker compose up" deja el endpoint /salud respondiendo en menos de 10 minutos.
- CA-09 (RNF-04): Sobre las 10 entregas de práctica, el veredicto del evaluador coincide con la corrección manual registrada en al menos 8 de ellas.

## 5. Plan de construcción por hitos

Horas disponibles: 20 h
Margen de imprevistos: 4 h

- H1 (2 h): Corpus del curso indexado y recuperación con citas. Cubre: RF-01. Se comprueba con: CA-01, CA-03.
- H2 (3 h): Guarda que impide entregar la solución y la registra en la traza. Cubre: RF-02. Se comprueba con: CA-02.
- H3 (4 h): Evaluador de entregas con veredicto por criterio. Cubre: RF-03. Se comprueba con: CA-04, CA-09.
- H4 (2 h): Servicio FastAPI en tres capas con la aprobación humana. Cubre: RF-04, RNF-03. Se comprueba con: CA-05, CA-08.
- H5 (5 h): Pruebas, documentación y ensayo de la defensa. Cubre: RNF-01, RNF-02, RNF-04. Se comprueba con: CA-06, CA-07.
