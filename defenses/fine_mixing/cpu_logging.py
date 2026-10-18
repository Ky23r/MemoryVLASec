"""Persist timings for preparation and fresh CPU validation."""
import argparse
import datetime
import json
from pathlib import Path
import time
from .common import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event', choices=['start', 'finish'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    parser.add_argument('--exit-code', type=int, default=0)
    args = parser.parse_args()
    path = args.root / 'logs' / args.phase / 'summary.json'
    if args.event == 'start':
        status = {'phase': args.phase, 'status': 'running', 'device': 'cpu',
                  'started_unix_seconds': time.time(),
                  'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'vram_peak_mib': None, 'stdout_log': str(args.root / 'logs' / (args.phase + '.log'))}
    else:
        status = json.loads(path.read_text())
        status.update(status='complete' if args.exit_code == 0 else 'failed', exit_code=args.exit_code,
                      elapsed_seconds=time.time() - status['started_unix_seconds'],
                      finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(path, status)
    write_json(args.root / 'status.json', status)


if __name__ == '__main__':
    main()
