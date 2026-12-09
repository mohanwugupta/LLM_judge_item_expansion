"""Transport-only recovery; preserve frozen original plan, receipts and run cap."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from leuven_expansion import stage1_collection as io
from . import unified_collection as collection


def provider_payload(body):
    result = copy.deepcopy(body)
    def visit(value):
        if isinstance(value, dict):
            value.pop('uniqueItems', None)
            for child in value.values(): visit(child)
        elif isinstance(value, list):
            for child in value: visit(child)
    visit(result['text']['format']['schema'])
    return result


def preflight():
    output, _ = collection.study.locations()
    command = [sys.executable, '-m', 'pytest', '-q']+[str(collection.study.ROOT/'tests'/t) for t in
        ['test_unified_collection_recovery.py', 'test_unified_labels.py', 'test_unified_collection.py', 'test_v6_collection.py']]
    result = subprocess.run(command, capture_output=True, text=True)
    record = dict(passed=result.returncode == 0, command=command, stdout=result.stdout, stderr=result.stderr,
        returncode=result.returncode, source_sha256=io.sha(Path(__file__)), original_plan_unchanged=True,
        correction='Provider rejected uniqueItems at free count. Remove only unsupported transport keyword; original local validation still enforces uniqueness. No auxiliary paid dispatch preceded correction.',
        budget_scope_unchanged=True)
    io.atomic_json(output/'collection/transport_recovery_preflight.json', record)
    if not record['passed']: raise ValueError('Transport recovery preflight failed')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--live', action='store_true')
    args = parser.parse_args(); record = preflight()
    if not args.live: print(json.dumps(record)); return
    cfg = collection.prepare(); native = collection.labels.auxiliary_payload
    with patch.object(collection.labels, 'auxiliary_payload', lambda *a, **kw: provider_payload(native(*a, **kw))):
        print(json.dumps(collection.collect(cfg, Path('/Users/mg9965/Desktop/abstract-task-feature-space/.env'))), flush=True)


if __name__ == '__main__': main()
