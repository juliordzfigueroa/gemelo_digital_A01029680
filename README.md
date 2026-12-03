# Gemelo Digital Aulas 3
### Prototipo técnico del gemelo digital del edificio Aulas 3

**Institución:** Tecnológico de Monterrey, Campus Santa Fe

**Bloque:** Investigación Gemelo Digital

| Integrante | Matrícula |
|---|---|
| **Julio César Rodríguez Figueroa** | A01029680 |

**Profesora:**
- María de la O Laura del Carmen Cuevas Cancino Esteva

---

## Descripción del proyecto

Un gemelo digital es una réplica virtual de un edificio que se mantiene al
día con lo que miden sus sensores. Este proyecto es el prototipo del gemelo de
**Aulas 3**: el edificio se escaneó piso por piso con un escáner láser Leica
BLK360, y su nube de puntos se ve en el navegador con Potree. Los sensores de
los salones miden CO₂, temperatura, humedad, luz y movimiento cada pocos
segundos, y un chat responde en español preguntas sobre cualquier espacio del
edificio.

### Objetivo principal

Que cualquier persona, sin conocimientos técnicos, pueda consultar desde el
navegador cómo está cada espacio de Aulas 3, cómo va a estar en las próximas
dos horas y qué tan confiable es la respuesta, incluso en los espacios que no
tienen sensor.

---

## Contexto

El gemelo resuelve tres problemas a la vez:

- **Pronosticar.** Las lecturas de los sensores son series de tiempo: cinco
  variables por espacio cada 5 minutos. Hay que predecir los valores que
  siguen y detectar los que se salen de lo normal.
- **Explicar en lenguaje natural.** Quien pregunta "¿cómo está el CO₂ del
  3308?" espera una respuesta clara. Un modelo de lenguaje redacta bien, pero
  puede inventar cifras, y una cifra inventada es peor que no responder: el
  usuario no tiene cómo notarlo.
- **Cubrir los espacios sin sensor.** El edificio tiene 59 espacios y solo 7
  tienen sensor. En la primera exportación de lecturas (del 1 al 11 de octubre
  de 2026), solo 4 salones dieron datos útiles.

La solución tiene tres partes: un **GRU** que pronostica hasta dos horas
adelante, comparado contra **SARIMAX**; **Llama 3.1 8B**, que solo redacta con
los datos que le entrega el código (RAG), y un **generador basado en física**
que estima los espacios sin sensor y las fechas que los sensores no midieron.
Llama corre en la misma computadora, así que ninguna lectura sale del Tec.

> **Fuentes:**
> 1. Sabiri, Y., Houmaidi, W., Bougrine, A., & El Mansour Billah, S. (2025). *Optimizing indoor environmental quality in smart buildings using deep learning*. https://doi.org/10.48550/arXiv.2509.26187
> 2. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-augmented generation for knowledge-intensive NLP tasks*. Advances in Neural Information Processing Systems, 33.
> 3. Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). *Survey of hallucination in natural language generation*. ACM Computing Surveys, 55(12), 1–38. https://doi.org/10.1145/3571730
> 4. Bacher, P., & Madsen, H. (2011). *Identifying suitable models for the heat dynamics of buildings*. Energy and Buildings, 43(7), 1511–1522. https://doi.org/10.1016/j.enbuild.2011.02.005

---

## Tecnologías utilizadas

| Herramienta | Uso principal |
|---|---|
| **Python 3.12** | Todo el sistema: limpieza de datos, modelos, generador y API |
| **PyTorch** (CUDA 12.8) | El GRU, con su celda escrita a mano |
| **statsmodels** | SARIMAX, la línea base contra la que se compara el GRU |
| **pandas, NumPy y SciPy** | Manejo de los datos y ajuste de las ecuaciones del generador |
| **FastAPI y Uvicorn** | La API: recibe las preguntas, busca los datos y sirve el visor |
| **Ollama con Llama 3.1 8B** | Redacta las respuestas del chat, local en la GPU |
| **Potree 1.8.2 y PotreeConverter 2.1.5** | El visor de nubes de puntos en el navegador y la conversión de los escaneos |
| **Starlette** | El servidor de escaneos, aparte de la API |
| **HTML, CSS y JavaScript** | La página del visor, el chat y el reloj del modo bucle |
| **Open-Meteo** | El clima exterior del campus, hora por hora |
| **Leica BLK360 y Cyclone REGISTER 360** | El escaneo del edificio y el registro de las nubes |
| **Circuitos Arduino (ESP32)** | Los sensores de CO₂, temperatura, humedad, luz y movimiento |
| **Git / GitHub** | Control de versiones |

---

## Ejecución del programa

- **En esta computadora** (la de desarrollo, con todo instalado): [docs/guia_esta_compu.md](docs/guia_esta_compu.md).
- **En otra computadora:** [Instalación](#instalación) y luego [Arrancar el sistema](#arrancar-el-sistema), más abajo.
- **Todos los comandos**, en PowerShell y Git Bash: [docs/comandos.md](docs/comandos.md).

---

## Qué hay ahora

| Componente | Qué hace | Estado |
|---|---|---|
| **GRU** | Predice CO₂, temperatura, humedad, luz y movimiento hasta 2 h adelante | listo |
| **SARIMAX** | Baseline estadístico contra el que se compara el GRU | listo |
| **LLM** | Llama 3.1 8B vía Ollama: redacta las respuestas con los datos que le da el código, y explica qué quiere decir "medido", "simulado" y "estimado" | listo; con fallas de redacción conocidas. En las explicaciones, el código revisa lo que escribe |
| **API** | FastAPI: recibe la pregunta, busca los datos (sensores, GRU o generador), le pide la frase al LLM | lista, con datos reales limpios y el semestre generado |
| **Visor** | Potree en el navegador: un escaneo por piso, marcadores por salón y chat con bienvenida. Una pantalla inicial elige entre la consulta libre y el modo bucle, que reproduce lo medido con un reloj; el panel se ensancha arrastrando su borde | listo; faltan los marcadores de los salones y corregir la altura entre pisos |
| **Servidor de escaneos** | Sirve las nubes convertidas, aparte de la API | listo |
| **Detector de anomalías** | Regla 3σ sobre la última lectura; el chat la usa en las preguntas de anomalía | listo; no detecta sensores atascados (medido) |
| **Generador** | Modelos de caja gris por variable: estima los salones sin sensor y simula el semestre; el chat responde con él por cualquier fecha | listo para salones; validado dejando uno fuera. Faltan el piso 4 y los demás tipos de espacio: esperan una exportación nueva de los sensores ([ideas](src/generator/README.md#para-cubrir-más-espacios-ideas-sin-decidir)) |

El GRU es de dos capas [128, 64], con un ID de espacio como rasgo para que un
solo modelo sirva a todo el edificio. Su celda recurrente está escrita a mano
siguiendo las ecuaciones 1 a 4 de la sección 4.2.7.2 del documento de
investigación.

Todo se entrena y se evalúa con **datos reales** de los sensores de Aulas 3
(desde el 1 de octubre de 2026): cuatro salones útiles, 3206, 3208, 3305 y
3308. La API los lee del archivo limpio mientras no haya acceso a la base de
datos del Tec.

---

## Instalación

Cuatro partes, en orden. La primera es para todo; las demás, según lo que
quieras correr.

| Para correr… | Necesitas |
|---|---|
| Entrenamiento, predicción, SARIMAX | 1 y 2 |
| La API sin LLM (`/context`) | 1 y 2 |
| La API completa (`/chat`) | 1, 2 y 3 |
| El visor con los escaneos | 1, 2, 3 y 4 |

### La máquina

| Pieza | Mínimo | Para qué |
|---|---|---|
| Windows 10 u 11 | | todo lo probado es en Windows |
| GPU NVIDIA, 8 GB de VRAM o más | recomendada | Llama 3.1 8B ocupa unos 5 GB. Sin GPU todo corre en CPU, pero cada respuesta de Llama tarda mucho más |
| RAM | 16 GB | el entrenamiento y Ollama al mismo tiempo |
| Disco | ~15 GB, más 134 GB si las nubes van en esa máquina | entorno con torch (~5 GB), modelo de Llama (~5 GB), nubes convertidas |
| Navegador | Chrome o Edge | el visor usa WebGL |

### Lo que no viene con `git clone`

El repositorio trae el código y la configuración. Esto hay que copiarlo,
descargarlo o generarlo en cada máquina:

| Qué | Dónde va | Cómo se consigue |
|---|---|---|
| Exportación de los sensores (CSV) y horario (`schedule.csv`) | `data/raw/` | copiarlos de la máquina de desarrollo |
| Datos limpios y clima | `data/processed/` | se generan: `ingestion.cleaning` e `ingestion.weather` (paso 2) |
| Modelo entrenado | `models/` | se entrena en unos minutos (paso 2), o se copia la carpeta |
| Modelo de Llama | dentro de Ollama | `ollama pull llama3.1:8b` (paso 3) |
| Librería de Potree | `web/potree/` | se descarga (paso 4) |
| Nubes convertidas (134 GB) | `D:\escaneos` o la carpeta de `SCANS_DIR` | copiar la carpeta, o servirlas desde otra máquina por red (ver *Nubes en otra máquina*, en [Variables de entorno](#variables-de-entorno)) |
| LAS de cada piso (136 GB) | cualquier carpeta | solo si se van a volver a convertir |

### PowerShell o Git Bash

Funciona en las dos terminales. Los comandos de Python, `pip`, `ollama` y
`uvicorn` son **idénticos**; solo cambia lo de esta tabla. Donde un paso es
distinto, el README trae las dos versiones; donde no, un solo bloque sirve
para ambas.

| Para… | PowerShell | Git Bash |
|---|---|---|
| Cambiar de disco y carpeta | `cd D:\Proyectos` | `cd /d/Proyectos` |
| Activar el entorno | `.\.venv\Scripts\Activate.ps1` | `source .venv/Scripts/activate` |
| Acentos en los mensajes | no hace falta | `export PYTHONUTF8=1` (una vez por consola) |
| Definir una variable de entorno | `$env:SCANS_DIR = "E:\escaneos"` | `export SCANS_DIR=E:/escaneos` |
| Pasar una ruta a un comando | `D:/las_A3` o `D:\las_A3` | `D:/las_A3` (con `\` y sin comillas se rompe) |
| Consultar la API | `Invoke-RestMethod http://localhost:8000/health` | `curl http://localhost:8000/health` |

Las rutas de los comandos de este README van con `/`, que funcionan igual en
las dos. Todos los comandos, con las dos versiones donde cambian, están en
[docs/comandos.md](docs/comandos.md).

### 1. Base: Python, repositorio y entorno

**Git** desde [git-scm.com](https://git-scm.com/download/win); con las
opciones por omisión instala también Git Bash.

**Python 3.10 a 3.14** (desarrollado con 3.12.10). Instalador de
[python.org](https://www.python.org/downloads/windows/): en la primera pantalla
**marca `Add python.exe to PATH`**. Con 3.14 todas las versiones de
`requirements.txt` y torch con CUDA tienen instalador para Windows (comprobado
el 5 de noviembre de 2026). Comprueba en una terminal nueva:

```powershell
git --version
py --list
```

**Clonar.** Los comandos de abajo usan SSH (`git@github.com:…`), que necesita
una clave SSH de esa máquina registrada en GitHub. Si no la tiene, clona por
HTTPS y Git pide iniciar sesión en el navegador la primera vez:

```
git clone https://github.com/juliordzfigueroa/gemelo_digital_A01029680.git
```

Muévete a donde quieras el repositorio, clónalo, y crea y activa el entorno
virtual.

**PowerShell:**

```powershell
cd D:\Proyectos
git clone git@github.com:juliordzfigueroa/gemelo_digital_A01029680.git
cd gemelo_digital_A01029680
py -3.12 -m venv .venv           # o py -3.14, según la que tengas
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Si contesta `running scripts is disabled on this system`, una sola vez:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Git Bash:**

```bash
cd /d/Proyectos
git clone git@github.com:juliordzfigueroa/gemelo_digital_A01029680.git
cd gemelo_digital_A01029680
py -3.12 -m venv .venv           # o py -3.14, según la que tengas
source .venv/Scripts/activate
export PYTHONUTF8=1
python -m pip install --upgrade pip
```

Funcionó si el prompt muestra `(.venv)`.

### 2. Componente GRU

**Dependencias.** PyTorch va aparte porque su versión con CUDA vive en otro
índice:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`cu128` corresponde a CUDA 12.8. Si la otra máquina tiene otro driver,
`nvidia-smi` dice qué versión de CUDA soporta y
[pytorch.org](https://pytorch.org/get-started/locally/) da el índice. **Sin GPU
NVIDIA**, usa `pip install torch` a secas: todo corre igual en CPU, más lento.

`requirements.txt` ya incluye lo que usa el módulo de clima (`httpx`), así que
no hay que instalar nada más para él. Lo único que necesita es **acceso a
internet** para consultar [Open-Meteo](https://open-meteo.com/), que es
gratuito y no pide registro ni clave. Si la red del campus bloquea el acceso,
el resto del sistema funciona igual; solo faltarán los datos de clima.

**Comprobar la GPU:**

```powershell
python check_gpu.py
```

**Datos y modelo.** Obligatorio en un clon nuevo: ni los datos de los sensores
ni los pesos se versionan, así que `data/` y `models/` llegan vacíos. Copia la
exportación de los sensores y el horario a `data/raw/`, y luego:

```powershell
cd src
python -m ingestion.cleaning "../data/raw/1 oct a 11 octubre 2026.csv"
python -m gru.train
```

Deja tres archivos en `models/`: `gru.pt`, `gru_normalizer.json` y
`gru_metadata.json`. Los tres son necesarios: sin el normalizador las salidas
no se pueden convertir a ppm ni a grados.

### 3. Componente LLM (Llama 3.1 vía Ollama)

Ollama es un programa aparte, no un paquete de pip. Instálalo desde
[ollama.com/download/windows](https://ollama.com/download/windows); queda
corriendo como servicio en segundo plano.

```powershell
ollama --version
ollama pull llama3.1:8b          # ~5 GB, una sola vez
```

Comprueba que responde, desde `src/`:

```powershell
python -m llm.llm_client
```

Debe terminar en `OK: Ollama respondió` seguido de una frase en español. Si
Ollama no está corriendo, el mismo comando dice qué falta y termina sin
tronar. Para arrancarlo a mano: `ollama serve`.

El modelo corre local: ninguna lectura sale de la máquina.

### 4. Componente visor (Potree)

Dos descargas, ninguna por pip y ninguna necesita permisos de administrador.

**La librería de Potree 1.8.2**, que usa la página del visor. No se versiona
(pesa 65 MB); va en `web/potree/`. Desde la raíz del repo.

PowerShell:

```powershell
Invoke-WebRequest https://github.com/potree/potree/releases/download/1.8.2/Potree_1.8.2.zip -OutFile $env:TEMP\potree.zip
Expand-Archive $env:TEMP\potree.zip $env:TEMP\potree -Force
New-Item -ItemType Directory -Force web\potree
Copy-Item $env:TEMP\potree\Potree_1.8.2\build, $env:TEMP\potree\Potree_1.8.2\libs, $env:TEMP\potree\Potree_1.8.2\LICENSE web\potree -Recurse -Force
```

Git Bash:

```bash
curl -L -o /tmp/potree.zip https://github.com/potree/potree/releases/download/1.8.2/Potree_1.8.2.zip
unzip -q -o /tmp/potree.zip -d /tmp/potree
mkdir -p web/potree
cp -r /tmp/potree/Potree_1.8.2/build /tmp/potree/Potree_1.8.2/libs /tmp/potree/Potree_1.8.2/LICENSE web/potree/
```

Debe quedar `web/potree/build/potree/potree.js`.

**PotreeConverter 2.1.5**, que convierte los LAS a formato Potree. Solo hace
falta en la máquina donde se convierten los escaneos.

PowerShell:

```powershell
Invoke-WebRequest https://github.com/potree/PotreeConverter/releases/download/2.1.5/PotreeConverter_2.1.5_x64_windows.zip -OutFile $env:TEMP\pc.zip
Expand-Archive $env:TEMP\pc.zip D:\tools\PotreeConverter -Force
D:\tools\PotreeConverter\PotreeConverter_2.1.5_x64_windows\PotreeConverter.exe --help
```

Git Bash:

```bash
curl -L -o /tmp/pc.zip https://github.com/potree/PotreeConverter/releases/download/2.1.5/PotreeConverter_2.1.5_x64_windows.zip
unzip -q -o /tmp/pc.zip -d /d/tools/PotreeConverter
/d/tools/PotreeConverter/PotreeConverter_2.1.5_x64_windows/PotreeConverter.exe --help
```

Si lo pones en otra ruta, define `POTREE_CONVERTER` (ver
[Variables de entorno](#variables-de-entorno)).

Los pasos para exportar, convertir y servir los escaneos están en
[Escaneos y visor](#escaneos-y-visor).

---

## Arrancar el sistema

Con todo instalado, el uso diario son **dos consolas** (más una opcional
para ver a Llama) y el navegador. Ollama
no necesita consola: corre como servicio de Windows.

```
Navegador (visor) ──► API :8000 ──► clasifica la pregunta ──► lectura, GRU (pronóstico) o generador
                         │                                 └─► Llama vía Ollama redacta la respuesta
                         └── nubes de puntos ◄── servidor de escaneos :8100
```

Las rutas de abajo son las de la máquina de desarrollo; en otra, usa la
carpeta donde clonaste el repositorio.

**Consola 1, servidor de escaneos.** PowerShell:

```powershell
cd C:\Users\A01029680\Desktop\RepositorioJCRF\gemelo_digital_A01029680
.\.venv\Scripts\Activate.ps1
cd src
python -m scans.server
```

Git Bash:

```bash
cd /c/Users/A01029680/Desktop/RepositorioJCRF/gemelo_digital_A01029680
source .venv/Scripts/activate
export PYTHONUTF8=1
cd src
python -m scans.server
```

Debe listar las cinco nubes. Con el visor abierto verás muchas líneas
`206 Partial Content`: son las peticiones por rangos de Potree, es normal.

**Consola 2, API y visor.** Igual que la consola 1, cambiando la última línea:

```
uvicorn api.api:app --port 8000
```

Debe decir `GRU cargado`, `Datos en memoria` y `Datos del generador: 2026-09-14
a 2026-12-06`. Ahí aparece cada pregunta que llega al chat.

La última línea necesita el semestre generado. Se prepara una vez, y otra vez
cada que cambien los datos limpios, en la consola 2 antes de arrancar la API:

```bash
python -m generator.calibrate     # parámetros de cada salón
python -m generator.validate      # el error típico que el chat pone en sus notas (~30 s)
python -m generator.generate      # el semestre completo (menos de un minuto)
```

Sin eso la API arranca igual, pero solo responde con lo medido.

**Consola 3, Llama (opcional).** Ollama ya corre como servicio, así que no hay
que arrancarlo; esta consola solo muestra su registro en vivo: cada respuesta
que redacta (`POST "/api/chat"`), cuánto tardó y a cuántos tokens por segundo.
No necesita el entorno activado. Git Bash:

```bash
tail -f "$LOCALAPPDATA/Ollama/server.log"
```

PowerShell:

```powershell
Get-Content "$env:LOCALAPPDATA\Ollama\server.log" -Wait -Tail 20
```

Para correr Ollama **en** esa consola en lugar de como servicio: cierra el
ícono de Ollama en la bandeja de Windows (clic derecho, *Quit Ollama*) y corre
`ollama serve`. Lo que Llama recibe exactamente (el prompt) no sale en este
registro; para verlo está `POST /context` en [localhost:8000/docs](http://localhost:8000/docs).

**Navegador:** [localhost:8000](http://localhost:8000). Primero eliges el
modo: **Consulta libre**, el chat solo, donde "ahora" es la última lectura de
los sensores, o **Bucle**, que se explica abajo. Los pisos cargan detrás de esa
pantalla. El chat empieza con una bienvenida: qué se le puede preguntar y qué
quieren decir las etiquetas de las respuestas. Pregunta nombrando el salón, por ejemplo "¿cómo está el CO₂
del 3308?" (lectura actual) o "¿cómo va a estar el CO₂ del 3308 en 30
minutos?" (pronóstico del GRU). Si no nombras salón ni piso, te pregunta cuál.
También por piso: "¿cómo está el piso 3?" responde con un resumen del piso y
después salón por salón, y deja visible solo ese piso; "todos los salones" hace
lo mismo con el edificio completo. Se puede preguntar por cualquier momento
del semestre ("¿cómo estuvo el 3308 el martes a las 10?") y por salones sin
sensor ("¿cómo está el 3201?").

Bajo cada respuesta aparece qué tipo de pregunta detectó, el salón o piso, el
momento si nombraste uno, el método si hubo pronóstico, y de dónde salen los
valores cuando no son lecturas: **simulado** (el salón tiene sensor, pero no
midió ese momento), **estimado** (no tiene sensor) o, en un piso, **medidos y
estimados** (**simulados y estimados** si ningún sensor midió ese momento).
Lo simulado y lo estimado los calcula el generador, no el GRU. Si una
etiqueta no queda clara, pregúntale: "¿qué significa estimado?", "¿por qué el
3201 sale estimado?".

**Modo bucle.** Reproduce lo que midieron los sensores, como un video del
pasado. Arriba del chat aparece un reloj que avanza cinco minutos por cada
segundo desde la fecha que elijas en "Empezar en", hasta que lo pauses. Por
omisión empieza donde arranca el tramo más largo sin huecos (con los datos de
hoy, el lunes 5 de octubre a las 15:35). Al llegar al final de lo medido
regresa a esa fecha y sigue corriendo; "Reiniciar" lo regresa a mano. La tabla
muestra los salones del piso que elijas a la hora del reloj, cada uno con su
etiqueta; donde los sensores no midieron (del 2 al 5 de octubre), los salones
con sensor salen simulados. En el chat, "ahora", "hoy", "ayer" y "el martes"
cuentan desde la hora del reloj, y bajo cada respuesta aparece la hora a la
que se preguntó. Si lo pausas en un momento medido, pregúntale al GRU cómo va
a estar un salón con sensor en las próximas dos horas, y luego avanza para
compararlo con lo que midió el sensor. "Cambiar", junto al nombre del modo,
regresa a la pantalla inicial sin volver a cargar los pisos.

El bucle no es una simulación: repetir lo medido es el ciclo fijo que la
problemática 3 del documento descarta para periodos largos. Para periodos
largos y salones sin sensor está el generador.

El panel de la derecha se ensancha o se angosta arrastrando su borde
izquierdo; doble clic lo regresa al ancho original, y el navegador recuerda el
ancho. Todo lo que se le puede preguntar, y lo que todavía no, está en
[src/llm/README.md](src/llm/README.md#qué-se-le-puede-preguntar). Para apagar,
`Ctrl+C` en cada consola.

---

## Prueba local completa

Todo en orden, desde `src/` con el entorno activado. Necesita la exportación
de los sensores y el horario en `data/raw/`.

```powershell
cd src
```

### 1. Limpiar los datos

```powershell
python -m ingestion.cleaning "../data/raw/1 oct a 11 octubre 2026.csv"
```

Acepta varios archivos a la vez. Escribe `data/processed/aulas3.parquet` y
`aulas3_report.json`, con cada valor descartado y por qué. Al final imprime
una tabla por espacio; hoy hay cuatro útiles: 206, 208, 305 y 308.

Después, el clima exterior de esas mismas fechas:

```powershell
python -m ingestion.weather
```

Descarga de [Open-Meteo](https://open-meteo.com/) (gratuito, sin clave) la
temperatura, humedad, radiación solar y nubosidad del campus, hora por hora,
y lo deja en intervalos de 5 minutos en `data/processed/weather.parquet`. Imprime
la comparación interior contra exterior por salón. Necesita internet.

### 2. Que la red aprende

```powershell
python -m gru.check
```

Entrena con una serie determinista, sin ruido ni huecos, cuya respuesta se
conoce. Debe terminar en `OK: la red aprende la estructura de una serie
conocida.` Si falla, el problema está en el código, no en los datos.

### 3. Entrenar y medir

```powershell
python -m gru.train
```

Imprime MAE, RMSE y R² por variable sobre el día de prueba —un día entre
semana que la red nunca vio— y el MAE por horizonte, de +5 a +30 min. Deja el
modelo en `models/`.

### 4. Una predicción concreta

```powershell
python -m gru.predict --space 308 --horizon 30     # directa, 30 min
python -m gru.predict --space 206 --horizon 120    # iterativa, 2 h
```

Toma la última hora de lecturas consecutivas del archivo y predice. "Ahora"
es la última lectura del archivo, no la hora actual. Esto muestra que el
modelo **corre**; qué tan bien acierta lo dice el paso 3.

### 5. Contra el baseline

```powershell
python compare_models.py
```

Entrena el GRU y ajusta SARIMAX sobre las mismas ventanas de prueba: SARIMAX
las toma de la misma clase que el GRU, así que coinciden por construcción. Con
una semana de datos SARIMAX gana; ver la advertencia al
final.

### 6. El horario contra los sensores

```powershell
python -m ingestion.schedule ../data/raw/schedule.csv
```

Compara movimiento y eCO₂ dentro y fuera de los bloques de clase, por salón y
día.

### 7. La API

```powershell
uvicorn api.api:app --port 8000
```

Abre [localhost:8000/docs](http://localhost:8000/docs) en el navegador y prueba
desde ahí:

- `POST /context` muestra la intención detectada, los datos y el prompt que
  recibiría Llama. **No necesita Ollama.**
- `POST /chat` devuelve la respuesta redactada por Llama. Necesita Ollama
  corriendo; sin él, las preguntas sobre las etiquetas ("¿qué significa
  estimado?") responden con el texto fijo y las demás dicen qué falta.

Con un cuerpo como:

```json
{"question": "¿Cómo va a estar el CO2 del 3308 en una hora?"}
```

En el modo bucle el visor manda además la hora del reloj, que pasa a ser
"ahora": `{"question": "...", "at": "2026-10-08T12:00:00"}`.

Los salones con sensor son 3206, 3208, 3305 y 3308; los demás salones de
clase de los pisos 0 a 3 responden con la estimación del generador (los del
piso 1 que no vienen en el horario, como un salón vacío), si se generó el
semestre (consola 2 de [Arrancar el sistema](#arrancar-el-sistema)). Para
comprobar desde la terminal que la API está arriba:
`Invoke-RestMethod http://localhost:8000/health` en PowerShell,
`curl http://localhost:8000/health` en Git Bash.

Para preguntas, usa `/docs` o el visor: desde la terminal los acentos de la
pregunta se corrompen con facilidad.

### 8. El visor

En otra consola, también desde `src/` y con el entorno activado:

```powershell
python -m scans.server
```

Con la API corriendo, abre [localhost:8000](http://localhost:8000). La línea
bajo el título dice cuántos pisos cargó; los que no están convertidos aparecen
como "sin convertir". Primero aparece la pantalla de los modos; el chat abre
con la bienvenida de `/welcome` (`/welcome?mode=replay` en el modo bucle).
Pregunta en el panel nombrando un salón o un piso: la pregunta va a `/chat`. En
el modo bucle, el reloj pide `/replay/state` una vez por segundo. Detalle en
[Arrancar el sistema](#arrancar-el-sistema).

---

## Datos reales

Qué dispositivo mide qué espacio está en [config/sensors.csv](config/sensors.csv),
y los espacios del edificio en [config/spaces.json](config/spaces.json).
Diferencias con el contrato de datos que hay que tener presentes:

| Variable | En los sensores reales |
|---|---|
| `co2` | eCO₂ **estimado** por un sensor MOX, no CO₂ medido: sube con productos de limpieza y no baja a ~420 ppm de noche |
| `light` | porcentaje (0–100), no lux |
| `motion` | fracción del intervalo de 5 min con detección, entre 0 y 1 |

La exportación de hoy va del 1 al 11 de octubre y casi no trae nada de tres
sensores: el 1 no aparece, el 2 tiene dos lecturas y el 8 aparece 18 minutos.
Los dos primeros están en la oficina de mentores del piso 4; el 8 está "sin
lugar" en `sensors.csv`, y falta confirmar si es el de la oficina de la
directora de programa de IDS que menciona el documento. Con una exportación
nueva el generador podría calibrar las oficinas (ver
[src/generator/README.md](src/generator/README.md#para-cubrir-más-espacios-ideas-sin-decidir)).

---

## La API

```powershell
uvicorn api.api:app --port 8000
```

| Endpoint | Para qué |
|---|---|
| `GET /health` | Estado del GRU, de los datos y de Ollama |
| `POST /chat` | Pregunta en lenguaje natural, respuesta redactada por Llama. Con `at`, la hora del reloj del modo bucle es "ahora" |
| `POST /context` | Lo mismo **sin** llamar a Llama: devuelve el prompt |
| `GET /welcome` | El primer mensaje del chat: qué se le puede preguntar y qué quieren decir las etiquetas, con los salones con sensor y el error típico tomados de los datos. Con `?mode=replay`, la del modo bucle |
| `GET /replay/range` | Lo que recorre el reloj del modo bucle: primer y último momento medido, dónde empieza por omisión y el hueco más largo |
| `GET /replay/state?at=` | Cada espacio a esa hora: sus valores y si son medidos, simulados o estimados; el reloj la pide en cada paso |
| `GET /spaces` | Pisos, salones con marcador y dimensiones, y la última lectura de cada uno; lo usa el visor |
| `GET /spaces/registry` | `config/spaces.json` tal cual, para la descarga del visor |
| `GET /viewer/` | La página del visor (`/` redirige aquí) |
| `GET /docs` | Interfaz para probar los endpoints desde el navegador |

Qué está conectado y qué no:

| Pieza | Estado |
|---|---|
| GRU, predicción directa e iterativa | real, desde `models/gru.pt` |
| Clasificación de la pregunta y prompts | real |
| Fuente de datos | archivo limpio `aulas3.parquet`; la base de datos del Tec queda pendiente (`TODO E5` en `api/retrieval.py`) |
| Detector de anomalías | regla 3σ con la media y sigma del entrenamiento; distingue "no encontró nada" de "no se pudo revisar" |
| Generador | el semestre generado (`data/processed/generated.parquet`): responde por fechas que los sensores no midieron y por salones sin sensor, siempre marcado como simulado o estimado |
| Preguntas sobre las etiquetas | Llama redacta a partir de hechos del código; el código revisa números, juicios y respuestas de sí o no, y si algo falla usa el texto fijo |
| Modo bucle | el reloj vive en el navegador (`web/replay.js`) y la API no guarda estado: cada pregunta lleva su hora, así que dos personas pueden usar modos distintos a la vez. El GRU solo pronostica desde la hora de lecturas que termina en el reloj |

Diseño de esta capa en [src/llm/README.md](src/llm/README.md).

---

## Escaneos y visor

```
Leica ──► un LAS por piso ──► scans.transform ──► PotreeConverter ──► D:\escaneos\A3-P0 … A3-P4
           (D:\las_A3)        (D:\las_A3_alineado)                     (metadata.json, hierarchy.bin, octree.bin)

Navegador ── página, /chat, /spaces ──► API               :8000
         └── nubes de puntos ─────────► servidor escaneos  :8100   (proceso aparte)
```

El servidor de escaneos va **aparte de la API** a propósito: las nubes pesan
decenas de GB y se quedan en la máquina con el disco, mientras la API y los
modelos pueden irse a la nube del Tec.

### 1. Exportar cada piso desde Leica

Los e57 de `D:\e57_A3` no sirven directo: PotreeConverter solo lee LAS y LAZ.
Desde el software de Leica, exporta **cada piso por separado** como LAS:

- **Con color (RGB).**
- Sin submuestrear: Potree arma los niveles de detalle solo.
- Con el nombre del e57 de ese piso, `Aulas_3.0.las` … `Aulas_3.4.las`, en una
  sola carpeta, por ejemplo `D:\las_A3`.

Un LAS pesa más o menos lo mismo que el e57 del que sale (de 12 a 41 GB por
piso, 136 GB los cinco). La copia alineada ocupa otro tanto y la conversión
otro más: cuenta con unos 420 GB libres en el disco D.

> **Si el proceso de Leica escribe en C.** El software de Leica usa C para sus
> temporales aunque el destino sea D. Si C no tiene espacio, exporta piso por
> piso en vez de todo junto.

### 2. Alinear los pisos

Cada piso se registró por separado en Leica y salió con su propio marco en
planta: las alturas coinciden, pero en planta cada piso queda desplazado y
dos de ellos girados unos 65°. El e57 con los cinco pisos juntos
(`D:\e57_A3\Aulas_3_Completo 1.e57`) sí los tiene en un marco común. El giro y
el desplazamiento que llevan cada piso a ese marco están medidos y guardados
en el campo `transform` de cada piso en [config/spaces.json](config/spaces.json).
Se midieron registrando un corte horizontal de cada piso contra el mismo corte
del combinado; el error mediano (`residual_cm`) es de 2 a 5 mm.

Desde `src/`:

```powershell
python -m scans.transform --floor all --input-dir D:/las_A3 --output-dir D:/las_A3_alineado
```

Escribe copias nuevas y no toca los originales; tarda unos 11 minutos para
los cinco. Si se vuelve a exportar un piso desde Leica **sin cambiar el
registro**, el mismo `transform` sigue sirviendo. Si se vuelve a registrar, hay
que medirlo de nuevo.

**La altura no está corregida.** El combinado no la resuelve: los pisos 1 y 2
no cuadran entre sí (el techo del piso 1 queda arriba del suelo del piso 2).
Las escaleras tampoco lo resuelven solas, porque los tramos se repiten en cada
piso y un ajuste automático puede empatar el tramo equivocado. Cuando se
conozca la corrección, va en el campo opcional `dz` del `transform` de cada
piso.

> **Coordenadas locales.** El proyecto se registró nube contra nube, sin
> dianas, así que el marco común tiene un origen arbitrario y no está
> georreferenciado. Para el visor no importa. Los marcadores de los salones se
> miden en ese marco.

### 3. Convertir

Desde `src/`, con los LAS alineados:

```powershell
python -m scans.convert --floor all --input-dir D:/las_A3_alineado
```

Unos 10 millones de puntos por segundo: menos de 10 minutos los cinco pisos.
Para uno solo, `--floor 1`.

Cada piso queda en la carpeta que dice su campo `cloud` en
[config/spaces.json](config/spaces.json), dentro de `D:\escaneos`. Para un
archivo con otro nombre: `--floor 2 --input D:/otra/ruta.las`.

### 4. Servir

```powershell
python -m scans.server
```

Al arrancar lista las nubes que encontró. Abrir
[localhost:8100](http://localhost:8100) devuelve esa misma lista en JSON.

Por qué no basta `python -m http.server`: Potree no descarga `octree.bin`
entero, pide solo los bytes de cada nodo (peticiones HTTP Range). Ese servidor
ignora los rangos y manda el archivo completo, y con un piso de 40 GB el visor
nunca termina de cargar. Además, la página viene de otro puerto, así que hace
falta CORS. `scans.server` hace las dos cosas.

### 5. Medir los salones

Separar la nube por salón es difícil, así que cada salón se representa con un
**marcador** (un punto) y sus **dimensiones**, guardados en
`config/spaces.json`. El marcador pone en la escena una etiqueta con el número
del salón y sus lecturas; las dimensiones quedan registradas, pero el
generador no las usa: el Tec no tiene los volúmenes de todos los salones, así
que calibra parámetros efectivos con las lecturas. Se miden en el mismo visor,
con un panel que **no aparece en la vista normal** para no confundir a quien
solo quiere preguntar: se abre con
[localhost:8000/viewer/?medir](http://localhost:8000/viewer/?medir).

1. Abre el menú de Potree (botón arriba a la izquierda) → *Herramientas* →
   medir un punto, y haz clic en el centro del salón.
2. Abre *Medir salones*, elige el salón en su lista y pulsa
   *Marcador ← último punto*.
3. Para el largo, el ancho y el alto: mide una distancia con Potree (la
   herramienta de altura para el alto) y pulsa *← última distancia* junto al
   campo que corresponde.
4. *Guardar en este espacio*. El marcador aparece en la escena.
5. Al terminar, *Descargar spaces.json* y reemplaza `config/spaces.json` con
   el archivo descargado. Recarga el visor: no hace falta reiniciar la API.

Lo medido se guarda en el navegador hasta que lo descargas, así que recargar
la página no lo borra.

### Variables de entorno

Las direcciones salen del entorno, para que el mismo código corra en esta PC
y en un contenedor. Sin definir nada, valen los valores locales:

| Variable | Por omisión | Para qué |
|---|---|---|
| `SCANS_DIR` | `D:\escaneos` | Carpeta que sirve `scans.server` y donde escribe `scans.convert` |
| `SCANS_URL` | `http://localhost:8100` | Dónde busca el visor las nubes |
| `SCANS_PORT` | `8100` | Puerto de `scans.server` |
| `VIEWER_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Páginas que pueden leer las nubes (CORS), separadas por coma |
| `POTREE_CONVERTER` | `D:\tools\PotreeConverter\…\PotreeConverter.exe` | Ruta del convertidor |
| `OLLAMA_URL` | `http://localhost:11434` | Dónde está Ollama. No es `OLLAMA_HOST`: ese nombre lo usa Ollama para otra cosa |

Para la consola actual, en PowerShell `$env:SCANS_DIR = "E:\escaneos"` y en
Git Bash `export SCANS_DIR=E:/escaneos`. **Para que quede fija** en esa
máquina, una sola vez y desde cualquiera de las dos terminales:

```
setx SCANS_DIR "E:\escaneos"
```

Vale para las consolas que se abran después, no para la actual.

**Nubes en otra máquina.** Dos formas:

- **Copiarlas.** Copia la carpeta `D:\escaneos` completa (134 GB) a un disco de
  la otra máquina y define `SCANS_DIR` con su ruta si no es `D:\escaneos`.
- **Servirlas por red** desde la máquina que las tiene. Ahí, arranca el
  servidor con `python -m scans.server --host 0.0.0.0`, abre el puerto 8100 en
  el firewall de Windows y agrega a `VIEWER_ORIGINS` la dirección desde la que
  se abre el visor. En la máquina de la API, define `SCANS_URL` con la IP del
  servidor de escaneos.

---

## Otros comandos

La lista completa, en PowerShell y Git Bash, está en
[docs/comandos.md](docs/comandos.md).

```powershell
python -m llm.classifier                               # cómo se rutean las preguntas
python -m llm.context                                  # los prompts por tipo
python -m anomaly.evaluate                             # precisión y recall del detector 3σ
python -m generator.calibrate                          # parámetros del generador para cada espacio
python -m generator.validate                           # validación dejando un salón fuera
python -m generator.generate                           # el semestre completo, del que responde el chat
```

| Opción | Para qué |
|---|---|
| `--data ruta` | Otro archivo con el contrato de datos; por omisión `data/processed/aulas3.parquet` |
| `--epochs N` / `--patience N` | Tope de épocas y épocas sin mejora antes de parar |
| `--label nombre` | Prefijo de los archivos guardados |

---

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| `Permission denied (publickey)` al clonar | Esa máquina no tiene clave SSH en GitHub: clona por HTTPS (Instalación, paso 1) |
| `python` no se reconoce | No marcaste `Add python.exe to PATH`, o no reabriste la terminal |
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `..venvScriptsActivate.ps1: command not found` | Estás en Git Bash: `source .venv/Scripts/activate` |
| `UnicodeEncodeError` o acentos rotos en Git Bash | `export PYTHONUTF8=1` en esa consola |
| `ModuleNotFoundError` | Estás fuera de `src/`, o el prompt no dice `(.venv)` |
| `No matching distribution found for torch` | Python fuera del rango 3.10–3.14 |
| `CUDA NO disponible` | Normal con la build de CPU; si esperabas GPU, revisa el índice `cuXXX` |
| `models/gru.pt does not exist` | Clon nuevo: entrena primero (Instalación, paso 2) |
| `gru_loaded: false` en `/health` | Lo mismo: falta entrenar |
| `No se puede conectar con Ollama` | Ollama no está instalado o no corre: `ollama serve` |
| `Ollama no tiene el modelo` | `ollama pull llama3.1:8b` |
| `/viewer/` da 404 | Falta la librería de Potree en `web/potree/` (Instalación, paso 4) |
| "Ningún piso disponible" en el visor | `scans.server` no corre, o `SCANS_DIR` no apunta a las nubes |
| Un piso dice "sin convertir" | No existe `D:\escaneos\A3-PN\metadata.json`: falta convertirlo |
| Errores de CORS en la consola del navegador | La dirección del visor no está en `VIEWER_ORIGINS` del servidor de escaneos |
| El visor carga pero la nube nunca aparece | Se sirve con un servidor sin soporte de Range; usa `scans.server` |
| Los pisos no quedan encimados | Se convirtieron los LAS originales y no los de `D:\las_A3_alineado` (paso 2 de Escaneos y visor) |
| Un salón sin sensor dice "todavía no tiene sensor" | Falta generar el semestre: los tres comandos del generador en la consola 2 de [Arrancar el sistema](#arrancar-el-sistema). Si ya está, es un tipo de espacio que nunca se midió (salas de juntas, laboratorios) |
| "¿Qué significa estimado?" responde con un texto largo y formal | Es el texto fijo: Ollama no respondió, o el código rechazó lo que redactó Llama (un número que no estaba en los hechos, un juicio). `POST /context` muestra los hechos y el prompt |
| El chat no muestra la bienvenida, o la muestra vieja | Recarga sin caché (`Ctrl+F5`) y revisa que la API se haya reiniciado después de actualizar |
| No aparece la pantalla de los modos, o el reloj se queda en "—" | Lo mismo: `Ctrl+F5` y reiniciar la API. "Sin datos medidos" en el reloj quiere decir que la API arrancó sin `aulas3.parquet` |
| En el modo bucle, el GRU no pronostica un salón con sensor | Necesita una hora seguida de lecturas que termine a la hora del reloj. Al 3305 le faltan lecturas seguido: solo la tiene en 4 de cada 10 momentos; el 3206 y el 3308, casi siempre |

---

## El contrato de datos

Cualquier fuente de datos debe entregar un DataFrame con estas columnas:

| Columna | Tipo | Nota |
|---|---|---|
| `timestamp` | datetime | hora local, intervalos de 5 min |
| `space_id` | int | identificador del espacio |
| `co2` | float | ppm |
| `temperature` | float | °C |
| `humidity` | float | %RH |
| `light` | float | % (0–100) |
| `motion` | float | fracción del intervalo con detección, 0 a 1 |

Los huecos se expresan como **filas ausentes**, no como NaN: es lo que pasa
cuando un nodo pierde la red.

---

## Estructura

```
src/common/        contrato de datos, ventanas, normalización, métricas, registro de salones
src/gru/          modelo, entrenamiento y predicción
src/sarimax/      baseline estadístico
src/anomaly/      detector de anomalías 3σ y su evaluación
src/generator/    generador de datos ambientales: una ecuación por archivo
src/llm/          clasificador y vocabulario, prompts, frases fijas, glosario de etiquetas, cliente de Ollama
src/api/          orquestador FastAPI, recuperación de datos (sensores o generador) y el estado del edificio para el modo bucle; también sirve el visor
src/scans/        alineación y conversión de escaneos, servidor de nubes
web/              página del visor Potree y el reloj del modo bucle (la librería, en web/potree/, no se versiona)
src/compare_models.py   GRU contra SARIMAX
docs/             guías, comandos, mapa del código, estándares de código y de commits, y hallazgos de ROBOD
data/, models/    datos y pesos (no versionados)
requirements.txt  dependencias, menos torch
check_gpu.py      diagnóstico de CUDA
```

## Documentación

| Documento | Contenido |
|---|---|
| [src/gru/README.md](src/gru/README.md) | Decisiones de diseño del GRU y qué queda abierto |
| [src/llm/README.md](src/llm/README.md) | La capa conversacional: qué se le puede preguntar, y el reparto de trabajo con el LLM |
| [src/sarimax/README.md](src/sarimax/README.md) | El baseline, y por qué no `s=288` |
| [src/anomaly/README.md](src/anomaly/README.md) | El detector 3σ: qué detecta y qué no, medido con anomalías inyectadas |
| [src/generator/README.md](src/generator/README.md) | El generador: cómo se calibra cada ecuación y qué tanto acierta en un salón sin sensor |
| [docs/guia_esta_compu.md](docs/guia_esta_compu.md) | Cómo correr el gemelo en la computadora de desarrollo, donde ya está todo instalado |
| [docs/comandos.md](docs/comandos.md) | Todos los comandos, en PowerShell y Git Bash |
| [docs/mapa_codigo.md](docs/mapa_codigo.md) | Guía para leer el código por partes: ideas, orden de lectura y preguntas para comprobar |
| [docs/estandar_codigo.md](docs/estandar_codigo.md) | Convención de documentación del código |
| [docs/estandar_commits.md](docs/estandar_commits.md) | Convención de mensajes de commit |
| [docs/hallazgos_robod.md](docs/hallazgos_robod.md) | Evaluación descartada de ROBOD |

---

## Advertencia sobre los resultados

Las métricas de hoy salen de **una semana de datos reales**: unos 4 días de
entrenamiento, un jueves de validación y un viernes de prueba. Sirven para
verificar que el pipeline funciona con sensores reales, no como resultado de
desempeño. Con esta cantidad de datos SARIMAX le gana al GRU en las cinco
variables; la comparación que vale es la que se haga con varias semanas.

La validación y la prueba se toman de días completos entre semana
(`PARTITION_MODE = "by_days"` en `config.py`), porque un corte cronológico
sobre una sola semana dejaba el fin de semana al final y calificaba al modelo
con el edificio vacío.
