# ROGII – Wellbore Geology Prediction (proyecto integrador)

Proyecto individual para una competencia de Kaggle de aprendizaje automático clásico.

- **Competencia:** [ROGII – Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction) (competencia de código, cerrada el 5 de agosto de 2026; los envíos se hicieron como *late submission*).
- **Autor:** Oscar Ruiz · GitHub `OscarRuiz22` · Kaggle `oscarivanruizruiz`
- **Resultado final:** RMSE público **14.167**, privado **14.395**. Lugar equivalente **4916 de 6125** equipos.

> Este reporte es honesto sobre lo que funcionó y lo que no. El modelo final **no llega** a la mitad superior de la tabla; las secciones 4 y 6 explican qué se probó y por qué.

## Estructura del repositorio

```
├── README.md                 # este reporte
├── pyproject.toml, uv.lock   # entorno con versiones fijas (uv)
├── datos/descargar.py        # descarga los datos con la API de Kaggle
├── libretas/
│   ├── 01-exploracion.ipynb
│   ├── 02-validacion-y-linea-base.ipynb
│   ├── 03-modelos.ipynb
│   └── 04-envio-final.ipynb  # autocontenida: datos -> submission.csv
├── src/                      # datos, atributos, alineacion, validacion, bitacora
├── experimentos.csv          # bitácora: un renglón por experimento
├── figuras/                  # gráficas de las libretas
└── leaderboard/              # capturas de envíos, tabla privada y lugar equivalente
```

## 1. El problema

En un pozo horizontal se perfora a ciegas entre capas de roca. Para cada pozo se conoce su trayectoria (`MD, X, Y, Z`), una señal de rayos gamma (`GR`) medida a lo largo del pozo, y un **typewell**: una curva de referencia de GR en función de la posición geológica `TVT` (*True Vertical Thickness*). Del `TVT` solo se conoce el tramo inicial del pozo (`TVT_input`); **hay que predecir `TVT` pie por pie en el resto del pozo** (la "zona de evaluación").

- **Datos:** 773 pozos de entrenamiento (con `TVT` completo) y ~200 pozos de prueba ocultos (con `TVT` oculto en la zona de evaluación).
- **Métrica:** RMSE sobre todos los renglones de prueba, en pies. Tiene sentido porque el error se mide en la misma unidad que la posición del pozo y penaliza más las desviaciones grandes, que son las que sacan al pozo de la capa objetivo. Una consecuencia práctica: unos pocos pozos muy mal predichos pesan mucho en el resultado.
- **Formato del envío:** `id = {pozo}_{índice de renglón empezando en 0}`, `tvt`. Al ser competencia de código, el envío es una libreta de Kaggle sin internet.

## 2. Los datos

Hallazgos de `libretas/01-exploracion.ipynb` y cómo cambiaron lo que hice:

1. **La zona a predecir ya viene definida en train.** `TVT_input` está vacío desde un renglón hasta el final en los 773 pozos. Empieza entre el renglón 851 y el 2392 (mediana ~1,700) y cubre entre 20 % y 88 % del pozo (mediana 74 %); en total son 3,783,989 renglones. *Decisión:* la validación predice exactamente ese tramo.
2. **Repetir el último TVT conocido da RMSE 15.91.** Es la línea base. El error por pozo tiene cola larga (mediana 10.7, media 12.8, máximo 70.6). *Decisión:* los modelos predicen la corrección `TVT − último TVT conocido`.
3. **Las reglas de capas planas fallan** (RMSE 111.3 y 107.5): la relación entre el cambio de `TVT` y el de `Z` cambia de signo según el pozo (correlación de −1 a +1). *Decisión:* hace falta información propia de cada pozo (GR y typewell).
4. **El nivel absoluto de `Z` no es comparable entre pozos** (≈2.86 a 3.04 millones, frente a TVT de ~10 mil). *Decisión:* usar cambios relativos al último punto conocido (`dz, dx, dy`).
5. **Falta más GR donde se predice** (media 31.5 % frente a 23.6 % en la zona conocida; varía de 0.4 % a 81 % por pozo). *Decisión:* no imputar; usar suavizados que ignoran faltantes y la fracción de faltantes en ventana como atributo.
6. **El TVT a predecir cae dentro del rango del typewell** en los 773 pozos, así que no hace falta extrapolar la referencia. En el pozo graficado se concentra en una franja angosta, lo que motivó buscar alrededor del último TVT conocido dónde encaja el GR.
7. **Columnas solo de entrenamiento:** `ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA` no existen en prueba; no se usan como atributos. La columna `Geology` del typewell tampoco se usó.

*Train contra prueba:* el `test/` visible solo contiene pozos de ejemplo tomados de train, así que no pude comparar distribuciones con la prueba real. La única comparación posible fue indirecta, mediante los puntajes públicos y privados (sección 3). Figuras en `figuras/01` a `05`.

## 3. La validación

- **Partición:** validación cruzada de 5 folds **por pozo** (`src/validacion.py`, semilla 0). Cada pozo está completo en entrenamiento o completo en validación, porque en la prueba todos los pozos son nuevos. Mezclar renglones del mismo pozo permitiría "reconocerlo" y daría puntuaciones demasiado buenas.
- **Imita a la competencia:** se predice la misma zona vacía de `TVT_input` y se mide el RMSE sobre todos los renglones juntos, como lo calcula la competencia.
- **Sin fugas:** solo se usan `TVT_input` antes de la zona, `MD, X, Y, Z, GR` y el typewell (`src/atributos.py`). Nunca `TVT` dentro de la zona ni las columnas `ANCC…BUDA`. El modelo final se eligió por validación, no por el leaderboard.
- **Muestreo:** para ir rápido se usa un renglón de cada 10 de la zona a predecir. Como es uniforme, estima bien el RMSE global (la línea base da 15.90 con el muestreo y 15.91 con todos los renglones).

**Validación contra leaderboard**

| envío | descripción | RMSE validación | LB público | LB privado |
|---|---|---|---|---|
| 1 | Línea base A (último TVT conocido) | 15.90 | 15.883 | 14.488 |
| 2 | M4: LightGBM + alineación GR–typewell | 14.295 | 14.167 | 14.395 |

La validación coincide con el público en ambos envíos (diferencia ≤ 0.13), lo que apoya que la partición imita a la competencia. El privado se parece menos: salió ~1.4 más bajo que la validación en la línea base, y **la mejora de M4 sobre A (≈ −1.6, −10 %) se ve en validación y en el público (−1.7) pero casi desaparece en el privado (−0.09)**. Con dos envíos no puedo distinguir la causa. Una posibilidad es que público y privado sean subconjuntos distintos de pozos y que la alineación ayude mucho en unos y perjudique en otros (sección 4), pero es una hipótesis que no probé.

## 4. La línea base y la ruta de mejora

Todos los números son RMSE de validación cruzada por pozo, salvo donde se indica. La bitácora completa está en `experimentos.csv`.

| experimento | RMSE | resultado |
|---|---|---|
| A: repetir el último TVT conocido | 15.901 | **línea base** |
| C: extrapolar la pendiente de TVT conocida | 120.734 | no funcionó |
| M1: LightGBM, geometría + GR + typewell (24 atributos) | 14.825 | −6.8 % |
| M1b: M1 con regularización fuerte | 14.928 | no mejoró |
| M2: solo atributos relativos | 15.359 | peor |
| M3: relativos + regularización fuerte | 15.307 | peor |
| Alineador GR–typewell solo (Viterbi) | 18.941 | peor que A |
| **M4: LightGBM + 5 atributos de alineación** | **14.295** | **−10.1 %** |

**Lo que no funcionó, y lo que aprendí:**

- **Extrapolar pendientes (C):** una pendiente pequeña por miles de pies acumula error enorme.
- **Quitar atributos "que identifican pozos" (M2, M3) y regularizar (M1b):** mi hipótesis era que atributos constantes dentro de cada pozo (nivel de Z, `ult_tvt`, etc.) hacían que el árbol "reconociera" pozos de entrenamiento. Los experimentos la **refutaron**: quitarlos empeoró el resultado, así que esos atributos aportan información real.
- **El alineador solo (`src/alineacion.py`):** busca por programación dinámica (Viterbi) la trayectoria TVT cuyo GR mejor empata con el del typewell, con calibración de escala y desplazamiento en la zona conocida, anclado al último TVT conocido y con cambios penalizados. Solo **empeora la línea base**: 18.463 contra 15.427 en los 300 pozos de búsqueda y 19.243 contra 16.201 en los 473 pozos reservados. Gana a la regla A en 351 de 773 pozos: acierta mucho en unos y se equivoca por 20–50 ft en otros, y esos fallos dominan el RMSE. En la búsqueda de hiperparámetros ganaron las configuraciones más rígidas (`lam=2.0`), es decir, cuanto más se le obliga a quedarse cerca del último TVT, menos se equivoca; el mejor valor quedó en el borde de la rejilla probada.
- **Incertidumbre:** ni la correlación de calibración ni el residuo del empate predicen cuándo falla el alineador (correlaciones de −0.17 y 0.07 con su error), así que con estas señales no se puede estimar la confianza por pozo.
- **Lo que sí ayudó:** usar la salida del alineador como **atributo** de LightGBM (M4). Mejora 3 de 5 folds (por fold, M1: 17.95, 14.61, 14.27, 13.00, 13.73; M4: 16.63, 13.60, 14.45, 13.06, 13.38).
- **Limitación:** los hiperparámetros del alineador se eligieron en 300 pozos que también participan en la validación cruzada de M4, lo que da un optimismo pequeño.

**Búsqueda de hiperparámetros de LightGBM:** `[PENDIENTE: resultado de la búsqueda aleatoria de 8 configuraciones (celda al final de la libreta 03). Escribe aquí cuál fue la mejor configuración y si mejoró o no a 14.295. Si no mejoró, dilo: "los parámetros base ya estaban bien".]`

## 5. El modelo final

- **Qué es:** `LGBMRegressor` (LightGBM) entrenado sobre 29 atributos (24 de geometría, GR y typewell + 5 de alineación) para predecir `delta = TVT − último TVT conocido`. La predicción es `último TVT + delta`.
- **Hiperparámetros de LightGBM** (los de `src/validacion.py::PARAMS_BASE`): 400 árboles, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=100`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=0`. Se fijaron a priori y se compararon con la regularización fuerte (M1b); ver arriba la búsqueda aleatoria.
- **Alineador:** `paso=5`, `rango=120`, `dtvt=0.5`, `max_salto=2`, `lam=2.0`, `corte=3.0`. `lam` se eligió buscando en 300 pozos y verificando en los 473 reservados (sección 4).
- **Entrenamiento:** sobre los 773 pozos, un renglón de cada 10 de la zona a predecir (378,751 renglones).
- **Tiempo:** `[PENDIENTE: pega aquí el tiempo de entrenamiento y de predicción que imprime la libreta 04 en el log de Kaggle (líneas "entrenado con ... en X s" y "N pozos, M renglones en Y s")]`.

## 6. El resultado

| | |
|---|---|
| Envío final | Kaggle, notebook `04-envio-final`, versión 1 |
| RMSE público | **14.167** |
| RMSE privado | **14.395** |
| Lugar equivalente | **4916 de 6125 equipos** (tabla privada) |
| Umbrales de la tabla privada | 10 % superior: ≤ 9.164 · 25 %: ≤ 9.464 · 50 %: ≤ 9.657 |

Como la competencia cerró, los envíos tardíos no aparecen en la tabla; el lugar equivalente se calculó con `src/lugar.py` sobre la tabla privada descargada (`leaderboard/tabla_privada.csv`), contando los equipos con mejor puntaje privado. Salida y capturas en `leaderboard/`. El resultado queda **lejos** de la mitad superior (≤ 9.657): mejora a la línea base trivial, pero no al nivel de los mejores métodos.

## 7. Qué haría con más tiempo

- **Estimar la confianza del alineador con la propia zona conocida:** correrlo sobre el último tramo conocido de cada pozo (donde sí tengo `TVT`) y usar ese error como medida de si confiar en él en la zona a predecir. Hoy el residuo del empate no sirve para eso.
- **Calibración no lineal** entre el GR del pozo y el del typewell, y emisión aprendida en lugar de una distancia fija.
- **Varias alineaciones** con distintos hiperparámetros y usar su desacuerdo como atributo.
- **Usar la columna `Geology` del typewell** (topes de formaciones), que no aproveché.
- **Entrenar con todos los renglones** (no uno de cada 10) y revisar los pozos con peor error.
- Investigar por qué la mejora no se reproduce en el privado (por ejemplo, validar por subconjuntos de pozos).

## 8. Equipo y uso de IA

- **Equipo:** trabajo individual (Oscar Ruiz). `[PENDIENTE: una línea sobre por qué fue individual, si quieres.]`
- **Uso de IA:** `[PENDIENTE: REESCRIBE ESTA SECCIÓN CON TUS PALABRAS. Base de lo que ocurrió:]` usé un asistente de IA (Claude, de Anthropic) para: planear el orden de trabajo; escribir una primera versión del código de `src/` y de las libretas; depurar errores de entorno (Kaggle, PowerShell, rutas); proponer experimentos (por ejemplo la alineación con programación dinámica); y redactar borradores de las conclusiones y de este reporte. Las decisiones sobre qué experimentos correr, la interpretación de los resultados y la revisión del código y del texto las tomé yo. *(Ajusta esto a lo que de verdad hiciste y entendiste; en la defensa responderás por todo.)*
- **Código ajeno:** no copié libretas públicas de la competencia.

## 9. Cómo reproducirlo

Requisitos: Python con [`uv`](https://docs.astral.sh/uv/), `git`, una cuenta de Kaggle que haya aceptado las reglas de la competencia.

```powershell
git clone https://github.com/OscarRuiz22/rogii-wellbore-geology.git
cd rogii-wellbore-geology
uv sync                                   # entorno con versiones de uv.lock
uv run kaggle auth login                  # autenticar con tu cuenta de Kaggle
uv run python datos/descargar.py          # descarga los datos a datos/crudos/ (~1.3 GB)

# libretas de análisis (opcional, en orden)
uv run jupyter nbconvert --to notebook --execute --inplace libretas/01-exploracion.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace libretas/02-validacion-y-linea-base.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace libretas/03-modelos.ipynb

# envío final: de los datos al archivo submission.csv
uv run jupyter nbconvert --to notebook --execute libretas/04-envio-final.ipynb --output 04-envio-final-ejecutada.ipynb
```

La última línea escribe `libretas/submission.csv`. **Aviso importante:** en una carpeta de datos descargada con la API, `test/` solo contiene pozos de ejemplo tomados de `train`, por lo que ese `submission.csv` local solo cubre esos pozos. El envío real se hace en Kaggle (competencia de código): se sube `libretas/04-envio-final.ipynb` (o se pega su código) a un notebook nuevo de la competencia, con Internet desactivado, y se usa *Save Version → Save & Run All (Commit)* y *Submit to Competition*. Kaggle vuelve a ejecutar la libreta con el `test/` oculto de ~200 pozos. La libreta 04 es autocontenida (incluye copias de `src/`), usa semilla fija y no necesita internet.
