# ROGII: Wellbore Geology Prediction

Proyecto integrador de aprendizaje automático sobre la competencia de Kaggle [ROGII: Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction), una competencia de código que ya cerró (mis envíos son *late submissions*). Proyecto individual.

**Autor:** Oscar Iván Ruiz Ruiz · **GitHub:** `OscarRuiz22` · **Usuario de Kaggle:** `oscarivanruizruiz`

**Resultado:** RMSE privado 14.395, público 14.167. Lugar equivalente 4916 de 6125 equipos.

## 1. El problema

Un pozo horizontal se perfora tratando de seguir una capa de roca. Para cada pie de la parte final del pozo hay que predecir el **TVT** (*true vertical thickness*), que aquí funciona como la posición geológica del pozo: en qué altura de la secuencia de capas va.

Para cada pozo se tiene:

- La trayectoria: profundidad medida (`MD`) y coordenadas (`X`, `Y`, `Z`).
- La señal de rayos gamma (`GR`), que mide la radiactividad natural de la roca y cambia según la capa.
- El TVT conocido hasta cierto punto (`TVT_input`).
- Un pozo de referencia (*typewell*), que dice cuánto GR corresponde a cada valor de TVT.

Hay 773 pozos de entrenamiento y unos 200 de prueba ocultos. El envío es una libreta de Kaggle sin internet, con `id = {pozo}_{renglón}` y la columna `tvt`.

La métrica es el **RMSE** (raíz del error cuadrático medio) sobre todos los renglones juntos. Tiene sentido porque se mide en pies, igual que el TVT, y castiga mucho los errores grandes: salirse bastante de la capa es peor que muchos errores pequeños.

## 2. Los datos

La exploración está en [`libretas/01-exploracion.ipynb`](libretas/01-exploracion.ipynb).

| Hallazgo | Qué cambió en el proyecto |
|---|---|
| La zona a predecir cubre del 20 % al 88 % de cada pozo (mediana 74 %), 3.78 millones de renglones en total. Empieza entre el renglón 851 y el 2392. Ningún pozo aporta más del 0.27 %. | Se valida prediciendo ese mismo tramo, y el RMSE global no está dominado por un pozo largo. |
| Repetir el último TVT conocido da RMSE 15.91. | Es la línea base. Los modelos predicen la corrección `delta = TVT − último TVT conocido`. |
| Suponer capas planas (TVT cambia igual que `Z`) da RMSE de 107 a 111, y la relación entre el cambio de TVT y el de `Z` cambia de signo de un pozo a otro. | El pozo va siguiendo la capa, así que la geometría sola no basta: hay que usar `GR` y el typewell. |
| El error de la línea base por pozo tiene mediana 10.7, media 12.8 y máximo 70.6. | Pocos pozos difíciles pesan mucho en el RMSE global. |
| Falta más `GR` donde se predice (31.5 % en promedio) que en la zona conocida (23.6 %). | Los faltantes se dejan como están (LightGBM los acepta) y se agrega la fracción de faltantes en una ventana como atributo. |
| En todos los pozos de entrenamiento el TVT a predecir cae dentro del rango del typewell. | Se puede buscar la posición del pozo comparando su `GR` con el del typewell, sin extrapolar. |
| Las columnas `ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL` y `BUDA` solo existen en entrenamiento. | No se usan como atributos. |

![Pozos de ejemplo](figuras/03_pozos_ejemplo.png)

En los cuatro pozos de ejemplo el TVT casi no se mueve después de la línea punteada (inicio de la zona a predecir), mientras `TVT − Z` cambia lentamente. Es una observación de cuatro pozos, no una regla.

El `test/` que se descarga con la API solo trae pozos de ejemplo tomados de entrenamiento, así que no pude comparar distribuciones con la prueba real. La única comparación posible es indirecta, con los puntajes públicos y privados (sección 3). Las demás figuras de la exploración están en [`figuras/`](figuras/).

## 3. La validación

En la prueba todos los pozos son nuevos. Por eso se usa **validación cruzada por pozo** con 5 particiones (*folds*) y semilla 0: cada pozo queda completo en entrenamiento o completo en validación, nunca partido. Si se mezclaran renglones de un mismo pozo, el modelo lo reconocería y la validación saldría demasiado optimista (fuga de información). La zona que se predice en validación es la misma zona vacía de `TVT_input` que tiene la prueba.

Los atributos solo usan información que también existe en la prueba. Nunca se usa el TVT de la zona a predecir ni las columnas `ANCC` a `BUDA`. Para ir más rápido, se entrena y valida con 1 de cada 10 renglones (la línea base da 15.90 con el muestreo y 15.91 con todos los renglones). El modelo final se eligió por validación, no mirando el leaderboard.

| Envío | Descripción | RMSE validación | LB público | LB privado |
|---|---|---|---|---|
| 1 | Línea base: último TVT conocido | 15.901 | 15.883 | 14.488 |
| 2 | M4: LightGBM + alineación | 14.295 | 14.167 | 14.395 |

La validación quedó muy cerca del leaderboard público (diferencias de 0.02 y 0.13). En el privado la mejora fue mucho menor: 0.09, contra 1.6 en validación y 1.7 en el público.

Una explicación probable, que no puedo comprobar, es que el conjunto privado tenga pozos distintos y más fáciles para la línea base. El error cambia mucho según los pozos: el mismo modelo va de 13.06 a 16.63 entre folds. Además, solo hay dos envíos, así que no alcanza para sacar una conclusión firme.

Limitación: los hiperparámetros del alineador se eligieron con 300 pozos que también participan en la validación cruzada, así que la validación de M4 es un poco optimista.

## 4. Línea base y ruta de mejora

Todos los experimentos están en [`experimentos.csv`](experimentos.csv).

| Experimento | RMSE validación | ¿Sirvió? |
|---|---|---|
| A: repetir el último TVT conocido | 15.901 | Línea base |
| C: extrapolar la pendiente de TVT conocida | 120.734 | No |
| M1: LightGBM con geometría, `GR` y typewell | 14.825 | Sí |
| M1b: M1 con regularización fuerte | 14.928 | No |
| M2: M1 sin los atributos constantes dentro de cada pozo | 15.359 | No |
| M3: M2 con regularización fuerte | 15.307 | No |
| Alineador `GR`–typewell como predicción directa | 18.941 | No |
| **M4: M1 más atributos de alineación** | **14.295** | **Sí, modelo final** |

**M2 y M3.** Mi hipótesis era que atributos que valen lo mismo en todos los renglones de un pozo (como el último TVT o la posición del último punto conocido) dejaban al modelo «reconocer» pozos de entrenamiento. Quité esos atributos y el resultado empeoró, así que la hipótesis no se sostuvo.

**La alineación.** Usa el algoritmo de Viterbi (programación dinámica): busca la trayectoria de TVT cuyo `GR` en el typewell se parece más al `GR` medido, empezando en el último TVT conocido y sin permitir saltos bruscos. La escala y el desplazamiento entre el `GR` del pozo y el del typewell se calibran en la zona conocida. Ver [`src/alineacion.py`](src/alineacion.py).

**Qué no funcionó.** El alineador solo le gana a la línea base en 351 de 773 pozos, y cuando falla se equivoca por mucho. Tampoco encontré una señal que avise cuándo confiar en él (correlación con el error de −0.17 y 0.07). Aun así, como atributo de LightGBM sí aporta: baja el error de 14.825 a 14.295, con mejora en 3 de 5 folds.

![Alineación por pozo](figuras/08_alineacion_por_pozo.png)

**Decisiones principales.**

- Predecir `delta` y no el TVT completo: la línea base ya da 15.9 y lo que cambia en la zona es del orden de decenas de pies. No probé predecir el TVT directamente.
- Usar la alineación como atributo y no como predicción final: sola da 18.94, con LightGBM da 14.295.
- Elegir `lam = 2.0` del alineador con 300 pozos y comprobarlo en otros 473 que no participaron en la elección.
- Elegir el modelo por validación y no por el puntaje público.

## 5. El modelo final

Es un **LightGBM** (árboles de decisión sumados uno tras otro, cada uno corrigiendo el error de los anteriores) que predice `delta`. La predicción final es el último TVT conocido más `delta`. Usa 29 atributos: 24 de posición, geometría, `GR` y typewell, y 5 de la alineación. Se entrena con los 773 pozos y 378,751 renglones.

| Hiperparámetro | Valor |
|---|---|
| `n_estimators` | 400 |
| `learning_rate` | 0.05 |
| `num_leaves` | 63 |
| `min_child_samples` | 100 |
| `subsample` / `subsample_freq` | 0.8 / 1 |
| `colsample_bytree` | 0.8 |
| `random_state` | 0 |
| `lam` del alineador | 2.0 |

**Cómo se eligieron.** En LightGBM se usaron los valores base y solo se comparó contra una variante con regularización fuerte, que fue peor. No se hizo una búsqueda amplia.

En el alineador se probaron cambios de un parámetro a la vez en 300 pozos (`lam`, `max_salto`, `rango`, `paso` y `corte`, 13 configuraciones). El mejor fue `lam = 2.0` (penaliza más que la trayectoria cambie). En los otros 473 pozos dio 19.243, contra 16.201 de la línea base. `lam = 2.0` quedó en el borde de los valores probados, así que quizá un valor mayor funcione mejor.

**Tiempo de entrenamiento.** Todo corre en CPU, sin GPU. La libreta 04 calcula los atributos de los 773 pozos, entrena el modelo y predice la prueba, e imprime el tiempo de cada etapa al ejecutarse.

### Error conocido en los atributos

En [`src/atributos.py`](src/atributos.py) las columnas se leen en el orden `MD, X, Y, Z` pero se asignan a las variables `md, z, x, y`. Por eso, los atributos que se llaman como si vinieran de `Z` o de `X`, `Y` en realidad contienen otra cosa:

| Atributo (nombre en el código) | Lo que realmente contiene |
|---|---|
| `dz` | cambio en `X` desde el último punto conocido |
| `dx` | cambio en `Y` |
| `dy` | cambio en `Z` |
| `dxy` | raíz de (cambio en `Y`)² + (cambio en `Z`)² |
| `inc_loc`, `inc_conocida` | pendiente de `X` respecto a `MD` (local, y en los últimos 200 renglones conocidos) |
| `z_ult` | última `X` conocida (del orden de 2.9 millones) |
| `off_ult` | último TVT conocido menos esa `X` |

El error no usa información que falte en la prueba, así que no hay fuga, y las tres coordenadas sí entran al modelo (`dy`, que es el cambio en `Z`, fue de los atributos con más ganancia en M1). Pero los nombres no corresponden a lo que miden y la distancia horizontal y las inclinaciones no son las que parecen. **Todos los resultados de este reporte se obtuvieron con ese error**, y el código del repositorio los reproduce tal como está. No sé cuánto cambiarían al corregirlo. La exploración (libreta 01) y la alineación no usan esos atributos y no están afectadas.

## 6. El resultado

| | |
|---|---|
| Envío final, RMSE público | 14.167 |
| Envío final, RMSE privado | 14.395 |
| Lugar equivalente (privado) | 4916 de 6125 equipos (percentil 80.3 desde arriba) |

Fue un envío tardío (*late submission*), así que no aparece en la tabla. Supera a la línea base (que habría quedado en el lugar 4970), pero no entra al 50 % superior, para lo que se necesitaba un RMSE de 9.657 o menos (9.464 para el 25 % y 9.164 para el 10 %).

![Envíos](<leaderboard/Captura de pantalla (36).png>)

La tabla privada está en [`leaderboard/tabla_privada.csv`](leaderboard/tabla_privada.csv) y el cálculo se repite con:

```bash
uv run python src/lugar.py leaderboard/tabla_privada.csv 14.395
```

## 7. Qué haría con más tiempo

- Corregir el error de columnas en `src/atributos.py`, volver a medir todo y reenviar.
- Buscar hiperparámetros de LightGBM con validación por pozo.
- Probar valores de `lam` mayores que 2.0, combinados con los demás parámetros del alineador.
- Estimar la confianza del alineador corriéndolo sobre el último tramo conocido de cada pozo, donde sí se conoce el TVT.
- Usar la columna `Geology` del typewell, que no aproveché.
- Entrenar con todos los renglones en lugar de 1 de cada 10 y estudiar los pozos con más error.

## 8. Equipo y uso de IA

**Equipo:** proyecto individual, Oscar Iván Ruiz Ruiz. Todas las partes las hice yo.

**Uso de IA.** Usé Claude (Anthropic) como asistente durante todo el proyecto, en concreto para:
- Configurar el entorno (`uv`, `git`, la API de Kaggle) y resolver errores de instalación, rutas y ejecución.
- Proponer experimentos, entre ellos la alineación con programación dinámica, y explicarme los conceptos donde me sentía perdido.
- Revisar el repositorio y corregir este README. En esa revisión se encontró el error de columnas descrito en la sección 5.



**Referencias.** No usé libretas ni discusiones de Kaggle como fuente de código. Durante el proyecto Claude consultó en la web una publicación sobre la solución en el lugar 192 de esta competencia ([zenn.dev/fusic/articles/240bd206835c53](https://zenn.dev/fusic/articles/240bd206835c53)) y la usé solo como contexto: me dio la idea general de comparar el `GR` del pozo con el typewell y una referencia de qué RMSE es posible. No copié código ni el método.

## 9. Cómo reproducirlo

Se necesita [uv](https://docs.astral.sh/uv/), una cuenta de Kaggle y haber aceptado las reglas de la competencia. El entorno queda fijado por `pyproject.toml` y `uv.lock`.

```bash
git clone https://github.com/OscarRuiz22/rogii-wellbore-geology.git
cd rogii-wellbore-geology
uv sync
uv run kaggle auth login
uv run python datos/descargar.py
uv run jupyter nbconvert --to notebook --execute --inplace libretas/04-envio-final.ipynb
```

El archivo queda en `libretas/submission.csv`. En la computadora solo cubre los pozos de prueba de ejemplo. Para obtener puntuación hay que agregar la competencia como *Input* en Kaggle, correr ahí la libreta 04 sin internet (*Save Version → Save & Run All*) y enviar su salida (*Submit to Competition*).

Las libretas 01 a 03 repiten el análisis y se corren en orden con el mismo comando. Las libretas 02 y 03 agregan renglones a `experimentos.csv` cada vez que se ejecutan.

### Estructura

```
datos/descargar.py     descarga los datos (no se suben al repositorio)
libretas/              exploración, validación, modelos y envío final
src/                   carga de datos, atributos, alineación, validación y lugar
figuras/               gráficas que generan las libretas
leaderboard/           capturas, tabla privada y lugar equivalente
experimentos.csv       bitácora de experimentos
```

Licencia: [MIT](LICENSE).
