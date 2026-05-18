#!/usr/bin/env python
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)

keys = sys.argv[2:]
val = config
for key in keys:
    if key.startswith('[') and key.endswith(']'):
        key = key[1:-1]
        if key.startswith("'") and key.endswith("'"):
            key = key[1:-1]
        elif key.startswith('"') and key.endswith('"'):
            key = key[1:-1]
    val = val[key]

if isinstance(val, list):
    print(' '.join(val))
else:
    print(val)
