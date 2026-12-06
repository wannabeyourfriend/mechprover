#!/bin/bash
# Replays /app/route.json from the start state and writes /logs/verifier/reward.json.
# The verifier scores malformed or missing routes as 0 instead of failing.
set -euo pipefail
mkdir -p /logs/verifier
python -m mechprover.env.verifier --reference /tests/reference.json --route /app/route.json --out /logs/verifier
