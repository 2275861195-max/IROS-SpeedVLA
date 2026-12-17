"""Check FW-11 equivalence against real saved controller inputs, without a policy."""

import json
import sys
from pathlib import Path
import numpy as np
from tve2 import SegmentExecutor


def replay(root):
    files = sorted((root / "results" / "fw11").glob("*.jsonl"))
    if not files:
        raise ValueError("no FW-11 records")
    steps = decisions = 0
    for path in files:
        ref = json.loads(path.read_text())
        executor = SegmentExecutor(open_window=11, close_window=11)
        sign = -1
        for row in ref["step_records"]:
            q = row["query_ordinal"]
            if executor.needs_query():
                executor.new_chunk(ref["query_records"][q]["generated_actions"])
            step = executor.next_step(sign)
            phase = row["execution_phase"]
            if (
                q != executor.chunk
                or step.u0 != phase["source_cursor_before"]
                or step.u1 != phase["source_cursor_after"]
            ):
                raise AssertionError((path, steps))
            action = row["sent_action"]
            np.testing.assert_array_equal(
                step.action, np.asarray(action, dtype=np.float32)
            )
            executor.history = (executor.history + [action])[-8:]
            next_sign = np.sign(action[6])
            executor.after_step(step, next_sign != sign, next_sign)
            sign = next_sign
            steps += 1
        decisions += executor.decision
    print(
        f"FW-11 matched: {len(files)} episodes, {steps} steps, {decisions} outside-window decisions"
    )


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
