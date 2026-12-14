#!/bin/zsh
# Usage: repro/scripts/import_gguf.sh MODEL_NAME PATH_TO.gguf
# Imports a GGUF into Ollama with the trained SYSTEM prompt and the decision capability.
set -e
model=$1
gguf=$2
digest="$(shasum -a 256 "$gguf" | cut -d' ' -f1)"
curl -s -T "$gguf" -X POST "http://localhost:11434/api/blobs/sha256:$digest"
python3 - "$model" "$digest" > /tmp/create.json <<'PY'
import json, sys
sys.path.insert(0, "training")
from prompt import SYSTEM
model, digest = sys.argv[1], sys.argv[2]
print(json.dumps({"model": model, "files": {model + "-q8_0.gguf": "sha256:" + digest},
                  "system": SYSTEM, "parameters": {"num_ctx": 2050},
                  "capabilities": ["decision"], "stream": False}))
PY
curl -s http://localhost:11434/api/create -d @/tmp/create.json
echo