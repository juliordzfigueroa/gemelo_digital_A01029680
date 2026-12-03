# Comandos

Todos los comandos del proyecto, en PowerShell y en Git Bash. Los de Python,
`pip`, `ollama`, `uvicorn` y `git` son iguales en las dos terminales: van en
un solo bloque. Cuando algo cambia, van las dos versiones.

Las rutas son las de la computadora de desarrollo; en otra, usa la carpeta
donde clonaste el repositorio. Los comandos de Python se corren desde `src/`
con el entorno activado, salvo donde se indica.

---

## Entrar al proyecto

Una vez por consola.

PowerShell:

```powershell
cd C:\Users\A01029680\Desktop\RepositorioJCRF\gemelo_digital_A01029680
.\.venv\Scripts\Activate.ps1
cd src
```

Git Bash:

```bash
cd /c/Users/A01029680/Desktop/RepositorioJCRF/gemelo_digital_A01029680
source .venv/Scripts/activate
export PYTHONUTF8=1      # acentos en los mensajes
cd src
```

---

## Arrancar el sistema

Cada uno en su propia consola:

```
python -m scans.server                 # consola 1: servidor de escaneos, puerto 8100
uvicorn api.api:app --port 8000        # consola 2: API y visor
```

Consola 3, opcional y sin activar el entorno: el registro de Llama en vivo.

PowerShell:

```powershell
Get-Content "$env:LOCALAPPDATA\Ollama\server.log" -Wait -Tail 20
```

Git Bash:

```bash
tail -f "$LOCALAPPDATA/Ollama/server.log"
```

En el navegador:

| Dirección | Qué abre |
|---|---|
| [localhost:8000](http://localhost:8000) | El visor, con la pantalla de los modos |
| [localhost:8000/viewer/?medir](http://localhost:8000/viewer/?medir) | El visor con el panel para medir salones |
| [localhost:8000/docs](http://localhost:8000/docs) | Los endpoints de la API, para probarlos |

Para apagar: `Ctrl+C` en cada consola.

---

## Comprobar que todo responde

La API:

```powershell
Invoke-RestMethod http://localhost:8000/health      # PowerShell
```

```bash
curl http://localhost:8000/health                   # Git Bash
```

Lo demás es igual en las dos:

```
python -m llm.llm_client             # Ollama responde y Llama redacta
ollama list                          # modelos descargados
ollama ps                            # modelo cargado en la GPU ahora
netstat -ano | findstr :8000         # qué programa usa el puerto 8000
```

Desde la raíz del repositorio, no desde `src/`:

```
python check_gpu.py                  # PyTorch ve la GPU
```

---

## Preparar los datos y los modelos

En un clon nuevo, o cuando llega una exportación nueva de los sensores. En
este orden, con la API apagada:

```
python -m ingestion.cleaning "../data/raw/1 oct a 11 octubre 2026.csv"   # varios archivos separados por espacio
python -m ingestion.weather          # clima de las mismas fechas (necesita internet)
python -m gru.check                  # opcional: la red aprende una serie conocida
python -m gru.train                  # entrena el GRU
python -m generator.calibrate        # parámetros del generador para cada espacio
python -m generator.validate         # error típico, dejando un salón fuera (~30 s)
python -m generator.generate         # el semestre completo (menos de un minuto)
python -m anomaly.evaluate           # opcional: precisión y recall del detector
```

Opciones de `gru.train`:

| Opción | Para qué |
|---|---|
| `--data ruta` | Otro archivo con el contrato de datos; por omisión `data/processed/aulas3.parquet` |
| `--epochs N` / `--patience N` | Tope de épocas y épocas sin mejora antes de parar |
| `--label nombre` | Prefijo de los archivos guardados |

---

## Revisar y medir

```
python -m gru.predict --space 308 --horizon 30     # pronóstico directo, 30 min
python -m gru.predict --space 206 --horizon 120    # pronóstico iterativo, 2 h
python compare_models.py                           # GRU contra SARIMAX en las mismas ventanas
python -m ingestion.schedule ../data/raw/schedule.csv   # horario contra sensores
python -m llm.classifier                           # cómo se rutean las preguntas
python -m llm.context                              # los prompts por tipo
python -m generator.co2                            # una ecuación del generador contra los datos
python -m generator.light                          # (igual: humidity, temperature, motion, occupancy)
```

---

## Escaneos

Solo si se vuelve a exportar un piso desde Leica:

```
python -m scans.transform --floor all --input-dir D:/las_A3 --output-dir D:/las_A3_alineado
python -m scans.convert --floor all --input-dir D:/las_A3_alineado
python -m scans.convert --floor 2 --input D:/otra/ruta.las     # un piso, con otro nombre de archivo
python -m scans.server --host 0.0.0.0                          # servir las nubes a otras máquinas de la red
```

Las rutas con `/` funcionan en las dos terminales. En Git Bash, una ruta con
`\` sin comillas se rompe.

---

## Instalar en otra computadora

Una sola vez. Crear y activar el entorno:

PowerShell:

```powershell
cd D:\Proyectos
git clone https://github.com/juliordzfigueroa/gemelo_digital_A01029680.git
cd gemelo_digital_A01029680
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si contesta `running scripts is disabled on this system`, una sola vez:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Git Bash:

```bash
cd /d/Proyectos
git clone https://github.com/juliordzfigueroa/gemelo_digital_A01029680.git
cd gemelo_digital_A01029680
py -3.12 -m venv .venv
source .venv/Scripts/activate
export PYTHONUTF8=1
```

Lo demás es igual en las dos:

```
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128   # sin GPU NVIDIA: pip install torch
pip install -r requirements.txt
ollama pull llama3.1:8b              # ~5 GB; Ollama se instala aparte desde ollama.com
```

Después, [Preparar los datos y los modelos](#preparar-los-datos-y-los-modelos).
Los pasos completos, con lo que hay que copiar a mano, están en la
[Instalación](../README.md#instalación) del README.

---

## Variables de entorno

Para la consola actual:

```powershell
$env:SCANS_DIR = "E:\escaneos"       # PowerShell
```

```bash
export SCANS_DIR=E:/escaneos         # Git Bash
```

Fija en esa computadora, desde cualquiera de las dos (vale para las consolas
que se abran después):

```
setx SCANS_DIR "E:\escaneos"
```

Qué variables hay y sus valores por omisión: [Variables de entorno](../README.md#variables-de-entorno),
en el README.

---

## Git

Igual en las dos:

```
git status                           # qué cambió
git pull                             # traer lo último de GitHub
git log --oneline -10                # los últimos commits
git checkout -b nombre-de-la-rama    # trabajar en una rama
git add archivo
git commit -m "Add something"
git push origin nombre-de-la-rama
```
