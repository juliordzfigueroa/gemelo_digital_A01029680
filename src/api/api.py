"""FastAPI orchestrator for the conversational layer.

The single entry point the viewer talks to. One request runs the whole chain:

    classify the question  ->  retrieve the data it needs  ->  build the prompt
    ->  ask the local LLM  ->  return the sentence

Every number in the answer comes from this process, never from the model. That
is the whole point of the retrieval-augmented pattern of section 4.3: the LLM
is a writer, not a calculator, and it is given no opportunity to be anything
else.

Where each step lives: llm/classifier.py reads the question, api/retrieval.py
fetches the data, llm/context.py and llm/floor_prompt.py write the prompt,
llm/llm_client.py talks to Ollama, and llm/replies.py and llm/glossary.py
hold every sentence the code writes on its own; api/replay.py serves the
clock of the viewer's loop mode. This file only routes between them and
serves the viewer.

Usage, from the src/ directory:
    uvicorn api.api:app --port 8000

Author:
    Julio César Rodríguez Figueroa (A01029680)

Last modified:
    2026-11-28 - The loop mode of the viewer: a question can bring the time
    of its clock as "now", and /replay serves the building at any moment.

Reference:
    Sections 4.3.1 to 4.3.4 of the research document.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace

from datetime import datetime

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import floors, origins, replay
from api import retrieval as ret
from api import sources as src
from common import config as cfg
from common import data as dat
from common import spaces
from gru import predict as pred
from llm import classifier, context, floor_prompt, glossary, llm_client, replies
from llm import formatting as fmt


# --------------------------------------------------------------------------
# Request and response shapes
# --------------------------------------------------------------------------
class Question(BaseModel):
    """Body of a /chat or /context request."""

    question: str = Field(min_length=1, max_length=500)
    # The time on the clock of the loop mode, which is the "now" of the
    # question; without it, now is the latest measured reading.
    at: datetime | None = None


class Answer(BaseModel):
    """Body of a /chat response. The viewer reads every field."""

    response: str
    intent_type: str
    space: int | None = None
    floor: int | None = None
    building: bool = False
    horizon_min: int | None = None
    forecast_method: str | None = None
    warning: str | None = None
    origin: str | None = None  # medido, simulado, estimado, mixto or generado; None for a fixed reply
    moment: str | None = None  # the date and time asked about, when the question named one


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan_handler(app: FastAPI):
    """Load the model and the stand-in data once, before serving.

    A missing checkpoint is not fatal: the service still starts so that
    /health can report what is wrong instead of refusing to boot, which is
    harder to diagnose.

    Args:
        app: The application being started.

    Yields:
        Control back to FastAPI while the app serves requests.
    """
    try:
        net, normalizer, metadata = pred.load_model()
        ret.STATE.update(net=net, normalizer=normalizer, metadata=metadata)
        print(f"GRU cargado: {net.n_parameters():,} parametros")
    except (FileNotFoundError, RuntimeError) as e:
        ret.STATE["model_error"] = str(e)
        print(f"ADVERTENCIA: el GRU no se pudo cargar: {e}")

    # TODO E5: replace with a connection to the Tec database. Everything
    # downstream reads this frame through retrieval.space_rows().
    try:
        data = dat.load_data()
        print(
            f"Datos en memoria: {len(data):,} filas, espacios "
            f"{sorted(int(s) for s in data[cfg.SPACE_COLUMN].unique())}, hasta "
            f"{data[cfg.TIME_COLUMN].max()}"
        )
    except FileNotFoundError as e:
        data = pd.DataFrame(columns=[cfg.TIME_COLUMN, cfg.SPACE_COLUMN, *cfg.ACTIVE_VARIABLES])
        print(f"ADVERTENCIA: sin datos: {e}")
    ret.STATE["data"] = data

    reason = src.load()
    if reason:
        print(f"Sin datos del generador: {reason}")
    else:
        first, last = src.covered()
        print(f"Datos del generador: {first:%Y-%m-%d} a {last:%Y-%m-%d}")
    yield


app = FastAPI(
    title="Gemelo Digital Aulas 3",
    description="Capa conversacional: GRU + Llama 3.1 8B vía Ollama.",
    version="0.1.0",
    lifespan=lifespan_handler,
)

# The viewer page lives with the API so /chat and /spaces are same-origin
# requests; only the clouds come from the scan server, which allows this origin.
if cfg.VIEWER_DIR.is_dir():
    app.mount("/viewer", StaticFiles(directory=cfg.VIEWER_DIR, html=True), name="viewer")


# --------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------
def _now(question: Question) -> pd.Timestamp:
    """The "now" of a question: the clock of the loop mode, or the latest reading.

    Args:
        question: The request body.

    Returns:
        The time the viewer sent, or the latest measured reading when it
        sent none.
    """
    if question.at is None:
        return ret.latest_time()
    return _naive(question.at)


def _naive(at: datetime) -> pd.Timestamp:
    """A time from the viewer, without its time zone: the data has none."""
    stamp = pd.Timestamp(at)
    return stamp.tz_localize(None) if stamp.tzinfo else stamp


def _moment(intent: classifier.Intent, now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, bool]:
    """The moment a question is about, and the start of its history period.

    Without a date, a weekday or a time it is now. The day comes from a date
    ("3 de noviembre"), a day counted from now ("ayer") or a weekday ("el
    martes"); the time from the hour or the part of the day. A day without a
    time is noon for the present state and the whole day for a history
    question; today without a time is simply now.

    Args:
        intent: The classified question.
        now: From _now(): the latest reading, or the clock of the loop mode.

    Returns:
        A tuple of (moment, start of the history period, whether the
        question named the moment).
    """
    day = _named_day(intent, now.date())
    if day is None and intent.at_time is None:
        return now, now - pd.Timedelta(hours=ret.HISTORY_HOURS), False

    day = day or now.date()
    start = pd.Timestamp(day)
    if intent.at_time is not None:
        at = pd.Timestamp(datetime.combine(day, intent.at_time))
    elif intent.kind == "history":
        end_of_day = start + pd.Timedelta(days=1) - ret.STEP
        return min(end_of_day, now) if day == now.date() else end_of_day, start, True
    elif day == now.date():
        at = now
    else:
        at = start + pd.Timedelta(hours=12)
    return at, at - pd.Timedelta(hours=ret.HISTORY_HOURS), True


def _named_day(intent: classifier.Intent, today) -> "datetime.date | None":
    """The calendar day a question names, counted from today when relative.

    Which week a bare weekday falls in follows the tense: a question about
    the future ("¿cómo estará el martes?") means the next Tuesday, anything
    else the last one, today included. "Pasado" and "próximo" override it.

    Args:
        intent: The classified question.
        today: The day of now, from _now().

    Returns:
        The day, or None when the question names none.
    """
    if intent.on_day is not None:
        return intent.on_day
    if intent.day_offset is not None:
        return today + pd.Timedelta(days=intent.day_offset).to_pytimedelta()
    if intent.weekday is None:
        return None

    back = (today.weekday() - intent.weekday) % 7
    ahead = (intent.weekday - today.weekday()) % 7
    if intent.week == "last":
        back = back or 7
    elif intent.week == "next":
        return today + pd.Timedelta(days=ahead or 7).to_pytimedelta()
    elif intent.kind == "forecast":
        return today + pd.Timedelta(days=ahead).to_pytimedelta()
    return today - pd.Timedelta(days=back).to_pytimedelta()


def _resolve(question: str, now: pd.Timestamp) -> tuple[classifier.Intent, pd.Timestamp, pd.Timestamp, bool]:
    """Classify a question and settle what moment it is about.

    A question naming a moment is answered as the state at that moment, even
    if it was worded as a forecast ("¿cómo estará el 10 de noviembre?"),
    since that state is already what the generator holds for that date; the
    returned intent says so, and the viewer labels it as a reading.

    Args:
        question: The question as typed.
        now: From _now().

    Returns:
        A tuple of (intent, moment, start of the history period, whether the
        question named the moment).
    """
    intent = classifier.classify(question)
    at, since, named = _moment(intent, now)
    if named and intent.kind == "forecast":
        intent = replace(intent, kind="current")
    return intent, at, since, named


def _target_and_data(
    intent: classifier.Intent, at: pd.Timestamp, since: pd.Timestamp
) -> tuple[int | None, int | None, dict]:
    """Decide what the answer is about, and fetch it.

    Order of precedence: a question about what a label means, a space named
    in the text, an unknown room number, a floor, the whole building. A
    question about a label comes back as "explain", for Llama to word and the
    code to check. Several outcomes need no LLM at all and come back as a
    "direct" sentence: a space with neither a sensor nor an estimate, an
    unknown room, no data for the moment asked about, an anomaly question
    about a generated value, a message that is not a question about the
    building, or a question that does not say where.

    Args:
        intent: The classified question, from _resolve().
        at: The moment of the question.
        since: Start of the period of a history question.

    Returns:
        The space id (None unless the answer is about one space), the floor
        (None unless it is about one floor) and the data dict, which holds
        either the input for context.build_prompt() or a "direct" answer.
    """
    question = intent.original_text
    space = intent.space_id

    if intent.terms:
        return None, None, _glossary_data(intent, space)

    if space is not None:
        measured = not ret.space_rows(space).empty
        label = str(spaces.labels().get(space, space))
        if not measured and src.generated_rows(space).empty:
            text = replies.no_sensor(label, spaces.aliases(space), ret.rooms_with_data(), question)
            return space, None, {"direct": text}
        if not measured and intent.kind == "anomaly":
            text = replies.reply("estimate_no_anomaly", question, subject=replies.capitalized(label))
            return space, None, {"direct": text}
        data = ret.retrieve(intent, space, at, since)
        if data.get("origin") is None and not data.get("error") and data.get("state") != "unavailable":
            return space, None, {"direct": _no_data_message(space, label, question)}
        return space, None, data

    if intent.unknown_room:
        text = replies.unknown_room(
            intent.unknown_room, question, classifier.FLOOR_SPACES, spaces.labels()
        )
        return None, None, {"direct": text}
    if intent.floor is not None:
        return None, intent.floor, floors.floor_data(intent, intent.floor, at, since)
    if intent.building:
        return None, None, floors.floor_data(intent, None, at, since)
    if intent.chat:
        return None, None, {"direct": replies.reply(intent.chat, question)}
    # A building question that does not say where. Answering about a default
    # space would report on a room the user never asked about.
    return None, None, {"direct": replies.reply("ask_target", question)}


def _glossary_data(intent: classifier.Intent, space: int | None) -> dict:
    """The facts and prompts for a question about what a label means.

    Args:
        intent: The classified question, with its terms.
        space: The space it names, or None.

    Returns:
        {"direct": the facts, which are the answer if Llama cannot be used,
         "explain": the prompts for Llama, the facts to check its answer
         against and the line the code adds after it}.
    """
    facts = origins.facts()
    # "¿por qué el 3201 sale estimado?": the definition, and what that space
    # gets, when the question names one.
    status, values = origins.space_status(space) if space is not None else (None, {})
    facts_text = glossary.explain(intent.terms, facts, status, **values)
    system, user = glossary.prompt(intent.original_text, facts_text)
    return {
        "direct": facts_text,
        "explain": {
            "system": system,
            "user": user,
            "facts": facts_text,
            "note": glossary.note(intent.terms, facts, status),
        },
    }


def _explained(data: dict) -> str:
    """Llama's answer about a label, checked; the facts as they are if it fails.

    Args:
        data: From _glossary_data().

    Returns:
        Llama's sentences followed by the code's line, or the facts when
        Ollama is off or Llama wrote a number that is not in them.
    """
    explain = data["explain"]
    try:
        text = llm_client.generate_answer(explain["system"], explain["user"])
    except RuntimeError:
        return data["direct"]
    if not glossary.grounded(text, explain["facts"]):
        return data["direct"]
    if not explain["note"]:
        return text
    return f"{text.rstrip()}\n\n{explain['note']}"


def _no_data_message(space: int, label: str, question: str) -> str:
    """Say there is nothing for that moment, and which dates there are for that space."""
    measured = ret.space_rows(space)[cfg.TIME_COLUMN]
    generated = src.generated_rows(space)
    measured_span = fmt.date_span(measured.min(), measured.max()) if len(measured) else "nada"
    generated_span = "nada"
    if not generated.empty:
        times = generated[cfg.TIME_COLUMN]
        generated_span = fmt.date_span(times.min(), times.max())
    return replies.reply(
        "no_data_moment", question, of_subject=replies.of_label(label),
        measured=measured_span, generated=generated_span,
    )


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Report whether the service can answer questions.

    Returns:
        A dict naming the state of the model, the data and Ollama. Never
        raises: a health check that fails to respond is useless.
    """
    ready, reason = llm_client.available()
    data = ret.STATE["data"]
    return {
        "status": "ok",
        "gru_loaded": ret.STATE["net"] is not None,
        "model_error": ret.STATE["model_error"],
        "ollama_required": True,
        "ollama_ready": ready,
        "ollama_detail": reason,
        "rows_in_memory": 0 if data is None else int(len(data)),
        "data_source": str(cfg.REAL_DATA.name),
        "anomaly_detector": "3sigma" if ret.STATE["normalizer"] is not None else "unavailable",
        "generated_rows": 0 if src.STATE["generated"] is None else int(len(src.STATE["generated"])),
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send a browser opening the bare address to the viewer."""
    return RedirectResponse("/viewer/")


@app.get("/spaces")
def get_spaces() -> dict:
    """List the floors and spaces the viewer draws, with their latest reading.

    Returns:
        The scan server address, the floor clouds, and every space with the
        name to show, its marker, dimensions and latest reading (empty when
        it has no sensor).
    """
    registry = spaces.read()
    labels = spaces.labels()
    now = ret.latest_time()
    output = []
    for space in registry["spaces"]:
        current = ret.current_data(int(space["space_id"]), now)
        if current["origin"] != "medido":
            # This lists what the sensors read; estimates are for the chat.
            current = {"timestamp": None, "readings": {}}
        output.append({
            "space_id": space["space_id"],
            "name": space["name"],
            "label": labels[int(space["space_id"])],
            "room": space.get("room"),
            "floor": space["floor"],
            "kind": space["kind"],
            "marker": space.get("marker"),
            "dimensions": space.get("dimensions"),
            "timestamp": current["timestamp"],
            "readings": current["readings"],
        })
    return {"scans_url": cfg.SCANS_URL, "floors": registry["floors"], "spaces": output}


@app.get("/spaces/registry")
def get_registry() -> dict:
    """Return config/spaces.json as it is on disk.

    The viewer merges the markers and dimensions measured in Potree into this
    copy and offers it for download, so every other field (alias, notes,
    descriptions) survives the round trip untouched.

    Returns:
        The parsed registry file.
    """
    return spaces.read()


@app.get("/welcome")
def welcome(mode: str | None = None) -> dict:
    """Return the first message of the chat, which the viewer shows when it opens.

    Args:
        mode: "replay" for the loop mode of the viewer; otherwise the
            welcome of the free questions.

    Returns:
        {"response": what the assistant answers and what the labels under an
        answer mean, with the rooms and dates of the data loaded}.
    """
    if mode == "replay":
        return {"response": glossary.welcome_replay(origins.facts(), replay.spoken_gap())}
    return {"response": glossary.welcome(origins.facts())}


@app.get("/replay/range")
def replay_range() -> dict:
    """Return the moments the clock of the loop mode goes through.

    Returns:
        The first and last measured interval, where the clock starts unless
        the user picks another moment, the longest gap and the minutes per
        step (api/replay.py).
    """
    return replay.measured_range()


@app.get("/replay/state")
def replay_state(at: datetime) -> dict:
    """Return how every space was at one moment of the replay.

    Args:
        at: The time on the clock, as "2026-10-05T15:35:00".

    Returns:
        The moment and, per space with a value then, its readings and their
        origin (api/replay.py).
    """
    return replay.building_state(_naive(at))


@app.post("/context")
def context_for(question: Question) -> dict:
    """Run the chain up to the prompt, without calling the LLM.

    Exists so the retrieval half can be tested and demonstrated when Ollama is
    not installed, and so a wrong answer can be traced to either the data or
    the model instead of guessing between them.

    Args:
        question: The request body.

    Returns:
        The classified intent, the retrieved data and both prompts.
    """
    now = _now(question)
    intent, at, since, named = _resolve(question.question, now)
    space, floor, data = _target_and_data(intent, at, since)
    system, user = None, None
    if data.get("explain"):
        system, user = data["explain"]["system"], data["explain"]["user"]
    elif not data.get("direct"):
        system, user = context.build_prompt(intent, data)

    return {
        "intent": {
            "kind": intent.kind,
            "variables": intent.variables,
            "space_id": space,
            "floor": floor,
            "building": data.get("scope") == "building",
            "chat": intent.chat,
            "terms": intent.terms,
            "horizon_min": intent.horizon_min,
            "moment": str(at) if named else None,
            "now": str(now),
        },
        "data": data,
        "system_prompt": system,
        "user_prompt": user,
    }


@app.post("/chat", response_model=Answer)
def chat(question: Question) -> Answer:
    """Answer one question about the building.

    Args:
        question: The request body.

    Returns:
        The generated sentence plus the routing decisions that produced it, so
        the viewer can show what the answer was based on.
    """
    intent, at, since, named = _resolve(question.question, _now(question))
    space, floor, data = _target_and_data(intent, at, since)
    if data.get("explain"):
        return Answer(response=_explained(data), intent_type=intent.kind)
    if data.get("direct"):
        return Answer(response=data["direct"], intent_type=intent.kind, space=space)

    system, user = context.build_prompt(intent, data)
    try:
        response = llm_client.generate_answer(system, user)
    except RuntimeError as e:
        # Returned as a normal body rather than a 5xx: the chain did its work
        # and the user is better served by a sentence explaining what is
        # missing than by an error the viewer has to interpret.
        response = f"No puedo responder ahora mismo. {e}"
    else:
        # The code adds what the model must not be trusted with: the
        # room-by-room detail of a floor, or the label of an estimate.
        detail = floor_prompt.detail(data) if data.get("scope") else ""
        if not data.get("scope") and data.get("origin") in ("simulado", "estimado"):
            detail = replies.origin_note(
                data["origin"], data["space"], spaces.aliases(space), data["based_on"],
                fmt.expected_error(data["expected_error"]), question.question,
                has_sensor=data.get("has_sensor", False),
            )
        if detail:
            response = f"{response.rstrip()}\n\n{detail}"

    is_forecast = intent.kind == "forecast"
    return Answer(
        response=response,
        intent_type=intent.kind,
        space=space,
        floor=floor,
        building=data.get("scope") == "building",
        horizon_min=data.get("horizon_min") if is_forecast else None,
        forecast_method=data.get("method") if is_forecast else None,
        warning=data.get("warning") or data.get("error") or data.get("detail"),
        origin=data.get("origin"),
        moment=str(at) if named else None,
    )
