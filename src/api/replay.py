"""The replay: the building as it was at any measured moment.

The loop mode of the viewer replays what the sensors measured, the way a
video replays the past. Its clock lives in the browser (web/replay.js): it
moves 5 minutes each second and asks this file two things, which moments
there are to replay and how every space was at one of them. Each value
comes from the same place the chat takes it from (api/retrieval.py): the
sensor if it measured that moment, the generator if it did not.

A replay is not a simulation. Repeating what was measured is a fixed cycle
that does not answer to the schedule, the occupancy or the weather (problem
3 of the research document); long periods and rooms without a sensor are
the generator's job.

Author:
    Julio César Rodríguez Figueroa (A01029680)

Last modified:
    2026-11-28 - Initial implementation.

Reference:
    Sections 3.2 and 4.3.5 of the research document.
"""

from __future__ import annotations

import pandas as pd

from api import retrieval as ret
from common import config as cfg
from common import spaces
from llm import formatting as fmt


def stretches() -> pd.DataFrame:
    """The stretches the sensors measured without a gap, in order.

    A gap is a period with no reading from any sensor for longer than
    retrieval.STALE, the 15 minutes the cleaning is willing to fill in.

    Returns:
        One row per stretch, with its "first" and "last" interval.
    """
    stamps = pd.Series(ret.STATE["data"][cfg.TIME_COLUMN].unique()).sort_values()
    stamps = stamps.reset_index(drop=True)
    stretch = (stamps.diff() > ret.STALE).cumsum()  # counts up after each gap
    return stamps.groupby(stretch).agg(["first", "last"]).reset_index(drop=True)


def measured_range() -> dict:
    """The moments the clock of the loop mode goes through.

    Returns:
        {"first", "last": the first and last measured interval;
         "start": where the clock starts unless the user picks another
         moment, the beginning of the longest stretch without a gap;
         "gap": the longest gap, as [last reading before, first after], or
         None; "step_min": minutes per step of the clock}. Every moment is
        None when there is no measured data.
    """
    parts = stretches()
    step_min = cfg.INTERVAL_SECONDS // 60
    if parts.empty:
        return {"first": None, "last": None, "start": None, "gap": None, "step_min": step_min}

    longest = (parts["last"] - parts["first"]).idxmax()
    gap = None
    if len(parts) > 1:
        # The gap after each stretch runs to the first reading of the next.
        gaps = parts["first"].shift(-1) - parts["last"]
        i = gaps.idxmax()
        gap = [str(parts.loc[i, "last"]), str(parts.loc[i + 1, "first"])]
    return {
        "first": str(parts["first"].iloc[0]),
        "last": str(parts["last"].iloc[-1]),
        "start": str(parts.loc[longest, "first"]),
        "gap": gap,
        "step_min": step_min,
    }


def spoken_gap() -> str:
    """The days of the longest gap, the way the welcome says them; "" without one."""
    gap = measured_range()["gap"]
    if gap is None:
        return ""
    return fmt.date_span(pd.Timestamp(gap[0]), pd.Timestamp(gap[1]))


def building_state(at: pd.Timestamp) -> dict:
    """How every space was at one moment: its values and where they come from.

    Args:
        at: The moment, the clock of the replay.

    Returns:
        {"at": the moment, "rooms": one entry per space with a value at that
        moment, in the order of the registry, each with space_id, label,
        floor, origin and readings}. A sensor that had stopped reporting is
        left out instead of showing its last reading as if it were current.
    """
    labels = spaces.labels()
    rooms = []
    for space in spaces.read()["spaces"]:
        space_id = int(space["space_id"])
        current = ret.current_data(space_id, at)
        if current["origin"] is None:
            continue
        if pd.Timestamp(current["timestamp"]) < at - ret.STALE:
            continue
        rooms.append({
            "space_id": space_id,
            "label": labels[space_id],
            "floor": space["floor"],
            "origin": current["origin"],
            "readings": current["readings"],
        })
    return {"at": str(at), "rooms": rooms}
