#!/usr/bin/env python3
"""One-time authorized public-weight download; no inference provider or paid API."""
import os
from pathlib import Path
import sys

sys.path.append('/private/tmp/iscci-v5-deps-20261207')
os.environ.update(HF_HOME='/private/tmp/iscci-v5-nli-hf',HF_HUB_DISABLE_TELEMETRY='1',
    HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_XET='1',HF_HUB_OFFLINE='0',
    HF_HUB_DOWNLOAD_TIMEOUT='120',HF_HUB_ETAG_TIMEOUT='60')
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parent
REVISION='fa2804872c3b4bd748f38c0185cc85775361e735'

if __name__=='__main__':
    destination=ROOT/'artifacts/semantic_retraining_v5_local_nli_model'/REVISION
    print(snapshot_download(repo_id='cross-encoder/nli-deberta-v3-small',revision=REVISION,
        local_dir=destination,token=False,max_workers=2,allow_patterns=[
            'config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
            'special_tokens_map.json','added_tokens.json','spm.model','README.md']))
