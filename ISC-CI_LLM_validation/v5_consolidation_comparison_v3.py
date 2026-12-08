#!/usr/bin/env python3
"""Final conservative comparison, preserving earlier safety-development artifacts."""
from functools import lru_cache
from pathlib import Path
import re
import sys
from unittest.mock import patch

import v5_consolidation_comparison_v2 as previous

CONFIG = Path(__file__).with_name('configs') / 'v5_consolidation_comparison_v3.json'
BASE_SAFE_PAIR = previous.safe_pair
LOGIC = {'and', 'or', 'if', 'unless', 'except', 'either', 'both', 'neither', 'nor'}


@lru_cache(maxsize=300000)
def safe_pair(left, right):
    def logic(text):
        return set(re.findall(r'[a-z]+', text.lower())) & LOGIC
    return BASE_SAFE_PAIR(left, right) and logic(left) == logic(right)


def run(audit=False):
    import json
    cfg = json.loads(CONFIG.read_text())
    output = previous.base.ROOT / cfg['output_directory']
    output.mkdir(parents=True, exist_ok=True)
    previous.base.io.freeze(output / 'logical_safety_sources.json', {
        str(Path(__file__)): previous.base.io.sha(Path(__file__)),
        str(CONFIG): previous.base.io.sha(CONFIG)})
    if audit:
        import audit_v5_consolidation as checks
        with patch.object(checks, 'revised', sys.modules[__name__]):
            checks.run()
    else:
        with patch.object(previous, 'CONFIG', CONFIG), patch.object(previous, 'safe_pair', safe_pair):
            previous.run()


if __name__ == '__main__':
    run(audit='--audit' in sys.argv[1:])
