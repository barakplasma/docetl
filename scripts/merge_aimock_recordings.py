"""Merge a directory of aimock recordings into one replayable fixture file.

Usage: python scripts/merge_aimock_recordings.py RECORDED_DIR OUTPUT_JSON

To record the live suite again (about $0.10 on gpt-6-luna), with a real
OPENAI_API_KEY and an empty DOCETL_HOME_DIR:

    npx -p @copilotkit/aimock@1.62.0 llmock --record --record-match-on request \\
        --port 4010 --provider-openai https://api.openai.com -f /tmp/rec
    OPENAI_BASE_URL=http://127.0.0.1:4010/v1 make tests-basic
    python scripts/merge_aimock_recordings.py /tmp/rec \\
        tests/fixtures/aimock/recorded/live_suite.json
"""

import json
import sys
from pathlib import Path


def merge(recorded: Path) -> list[dict]:
    fixtures: dict[str, dict] = {}
    for path in sorted(recorded.rglob("*.json")):
        for fixture in json.loads(path.read_text())["fixtures"]:
            response = fixture["response"]
            # Transient provider errors were retried; replay only the answers.
            if response.get("status", 200) >= 400 or "raw" in response:
                continue
            # aimock keeps only the first vector of an embedding batch, so a
            # replay would be silently wrong. Those tests stay live-only.
            if "embedding" in response:
                continue
            # Tests run in parallel, so call order is not stable: one answer
            # per distinct request, however often it is asked.
            fixture["match"].pop("sequenceIndex", None)
            fixture.pop("metadata", None)
            fixtures.setdefault(json.dumps(fixture["match"], sort_keys=True), fixture)
    return [fixtures[key] for key in sorted(fixtures)]


if __name__ == "__main__":
    merged = merge(Path(sys.argv[1]))
    lines = ",\n".join(json.dumps(fixture) for fixture in merged)
    Path(sys.argv[2]).write_text(f'{{"fixtures": [\n{lines}\n]}}\n')
    print(f"{len(merged)} fixtures")
