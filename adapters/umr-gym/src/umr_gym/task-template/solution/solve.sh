#!/bin/bash
# Oracle: replay the reference route through the umr tool, one elementary step per call.
set -euo pipefail
cd /app
{{oracle}}
umr show
