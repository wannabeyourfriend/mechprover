# Shared UMR-Gym base image: Python, RDKit, the pinned UMR executor and the umr tool.
# Build context is the repository root:
#   docker build -f docker/umr-gym/Dockerfile -t umr-gym-base:<version> .
# or python -m umr_gym.e2b build-template in adapters/umr-gym (E2B template of the same name).
FROM python:3.12-slim

# Optional Debian mirror (deb.debian.org returns 502 on some networks); empty uses the default.
ARG DEBIAN_MIRROR=
# Terminus-2 needs tmux and asciinema; task containers have no network, so install them here.
RUN if [ -n "$DEBIAN_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org|$DEBIAN_MIRROR|g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends tmux asciinema \
    && rm -rf /var/lib/apt/lists/*

# Same pins as UMR-Language/requirements.txt, without PySide6 (drawing only).
RUN pip install --no-cache-dir rdkit==2026.9.1 pydantic==2.12.4 "numpy>=2,<3"

COPY vendor/UMR-Language /opt/mechprover/vendor/UMR-Language
COPY adapters/umr-gym/src/umr_gym /opt/mechprover/adapters/umr-gym/src/umr_gym
COPY pyproject.toml /opt/mechprover/pyproject.toml
COPY src/mechprover /opt/mechprover/src/mechprover

RUN pip install --no-cache-dir --no-deps /opt/mechprover \
    && python -c "from umr import VERSIONS; import mechprover.env.verifier; import umr_gym.harness" \
    && umr --help > /dev/null

# Explicit so the E2B template built from this file runs as root too (E2B's default user is `user`).
USER root
ENV UMR_WORKDIR=/app
WORKDIR /app
