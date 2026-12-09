"""Rank GPU dispatches in the third captured DBNet invocation."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    runs = {}
    for line in args.events.read_text().splitlines():
        event = json.loads(line)
        if event["record_type"] == "dispatch_event" and event["valid"] and event["derived_time_available"]:
            runs.setdefault(event["submission_id"], []).append(event)
    third = list(runs.values())[2]
    for event in sorted(third, key=lambda e: e["duration_ns"], reverse=True):
        print(f'{event["duration_ns"] / 1e6:8.3f} ms  {event["key"]}')
