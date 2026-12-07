"""Event log.

Every event is one row: time, UE, event type, and optional fields. Event types:

  ATTEMPT      decision point: handover triggered (A3: measurement report). Fields: source, target,
               attempt_id, mechanism, params (serving-cell parameters), candidates
  HO_COMMAND   command delivered to the UE (attempt_id)
  HO_EXEC      UE starts execution (detaches from source; interruption starts)
  HO_COMPLETE  execution succeeded; serving := target
  HOF          execution failed (target SINR below threshold); fields: reest_cell
  RLF          radio link failure in the serving cell; fields: attempt_id (attempt in progress
               or -1), reest_cell
  REEST        re-establishment complete; serving := reest_cell
  PREP         CHO/LTM: another candidate prepared within an open attempt (decision point)
  LTM_SWITCH   LTM: network cell-switch decision (decision point)
  ATTEMPT_RELEASED  CHO/LTM: last candidate released without execution

Milestone 4 adds measurement-history windows for every decision point.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

EVENT_COLUMNS = ["t_s", "ue", "event", "source", "target", "attempt_id", "reest_cell", "mechanism"]


class EventLog:
    def __init__(self):
        self.rows: list[dict[str, Any]] = []

    def add(self, t_s: float, ue: int, event: str, **fields: Any) -> None:
        row = {"t_s": float(t_s), "ue": int(ue), "event": event, "source": -1, "target": -1,
               "attempt_id": -1, "reest_cell": -1, "mechanism": ""}
        row.update(fields)
        self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=EVENT_COLUMNS)
        df = pd.DataFrame(self.rows)
        for c in ("ue", "source", "target", "attempt_id", "reest_cell"):
            df[c] = df[c].astype(int)
        return df

    def __len__(self) -> int:
        return len(self.rows)
