# Correr el gemelo en esta computadora

Guía para la computadora de desarrollo (Windows 11, RTX 4090), donde ya está
todo instalado: el entorno de Python, Ollama con Llama, los datos, los modelos
y las nubes de puntos. No hay que instalar nada: solo abrir dos consolas y el
navegador.

Para otra computadora, sigue la [Instalación](../README.md#instalación) del
README. Todos los comandos, en PowerShell y Git Bash, están en
[comandos.md](comandos.md).

---

## Qué hay en esta computadora

| Qué | Dónde |
|---|---|
| Repositorio | `C:\Users\A01029680\Desktop\RepositorioJCRF\gemelo_digital_A01029680` |
| Entorno de Python 3.12.10 | `.venv\`, dentro del repositorio |
| Exportación de los sensores y horario | `data\raw\` |
| Datos limpios, clima y semestre generado | `data\processed\` |
| GRU y parámetros del generador | `models\` |
| Librería de Potree | `web\potree\` |
| Nubes convertidas de los 5 pisos | `D:\escaneos\A3-P0` a `A3-P4` |
| LAS por piso, originales y alineados | `D:\las_A3` y `D:\las_A3_alineado` |
| Escaneos originales (e57) | `D:\e57_A3` |
| PotreeConverter 2.1.5 | `D:\tools\PotreeConverter\` |
| Ollama con `llama3.1:8b` | Arranca solo con Windows (ícono en la bandeja) |

Nada de `data\`, `models\`, `web\potree\` ni del disco D está en GitHub. Si
se borra, se vuelve a generar con los pasos de
[Cuando llegue una exportación nueva](#cuando-llegue-una-exportación-nueva).

---

## Antes de cada consola

Abre la terminal, entra al proyecto y activa el entorno.

Git Bash:

```bash
cd /c/Users/A01029680/Desktop/RepositorioJCRF/gemelo_digital_A01029680
source .venv/Scripts/activate
export PYTHONUTF8=1
cd src
```

PowerShell:

```powershell
cd C:\Users\A01029680\Desktop\RepositorioJCRF\gemelo_digital_A01029680
.\.venv\Scripts\Activate.ps1
cd src
```

Funcionó si el prompt muestra `(.venv)`.

---

## Arrancar

### 1. Prender el servidor de escaneos (consola 1)

```
python -m scans.server
```

Debe listar las cinco nubes. Déjala abierta.

### 2. Prender la API y el visor (consola 2)

```
uvicorn api.api:app --port 8000
```

Debe decir `GRU cargado`, `Datos en memoria` y `Datos del generador:
2026-09-14 a 2026-12-06`. Aquí aparece cada pregunta que llega al chat.

### 3. Abrir el visor

Abre [localhost:8000](http://localhost:8000) en el navegador y elige un modo:

- **Consulta libre:** el chat, con la última lectura de los sensores como
  "ahora".
- **Bucle:** un reloj que repite lo que midieron los sensores desde la fecha
  que elijas; el chat responde desde la hora del reloj.

### 4. Ver a Llama (opcional, consola 3)

No necesita el entorno activado. Muestra cada respuesta que redacta Llama y
cuánto tardó.

Git Bash:

```bash
tail -f "$LOCALAPPDATA/Ollama/server.log"
```

PowerShell:

```powershell
Get-Content "$env:LOCALAPPDATA\Ollama\server.log" -Wait -Tail 20
```

---

## Apagar

`Ctrl+C` en cada consola. Ollama se queda corriendo en la bandeja; no
estorba.

---

## Después de cambiar el código

Después de un `git pull` o de editar algo en `src/`: `Ctrl+C` en la consola 2,
vuelve a correr `uvicorn api.api:app --port 8000` y recarga el navegador con
`Ctrl+F5`. Si solo cambió algo en `web/`, basta con `Ctrl+F5`.

---

## Cuando llegue una exportación nueva

### 1. Copiar el archivo

Copia el CSV de la exportación a `data\raw\`. Si un sensor cambió de salón,
corrige antes `config/sensors.csv`.

### 2. Limpiar los datos (con la API apagada, en la consola 2)

```
python -m ingestion.cleaning "../data/raw/1 oct a 11 octubre 2026.csv" "../data/raw/NUEVA.csv"
```

Cambia `NUEVA.csv` por el nombre del archivo. Las lecturas que se repiten
entre archivos se quitan solas.

### 3. Descargar el clima de esas fechas (necesita internet)

```
python -m ingestion.weather
```

### 4. Reentrenar el GRU

```
python -m gru.train
```

### 5. Recalibrar y regenerar el semestre

```
python -m generator.calibrate
python -m generator.validate
python -m generator.generate
```

### 6. Prender la API otra vez

El paso 2 de [Arrancar](#arrancar).

---

## Si algo no funciona

| Síntoma | Qué hacer |
|---|---|
| `[Errno 10048]` al arrancar la API | Ya hay otra API en el puerto 8000, quizá en otra consola. Ciérrala, o busca qué lo usa con `netstat -ano \| findstr :8000` (igual en las dos terminales) |
| "Ningún piso disponible" en el visor | La consola 1 no está corriendo, o el disco D no está conectado |
| El chat dice que no se puede conectar con Ollama | Abre Ollama desde el menú Inicio, o corre `ollama serve` en otra consola |
| No aparece la pantalla de los modos | Recarga con `Ctrl+F5` |
| `..venvScriptsActivate.ps1: command not found` | Estás en Git Bash: `source .venv/Scripts/activate` |
| Otra cosa | La tabla completa está en [Si algo falla](../README.md#si-algo-falla), en el README |
