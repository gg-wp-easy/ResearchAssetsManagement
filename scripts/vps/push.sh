#!/usr/bin/env bash
# Run on your computer: copies the lab to the VPS of the trading bot and installs the daily plan there.
#
#   VPS=user@host bash scripts/vps/push.sh
#
# What goes to the server (REMOTE_DIR, default /opt/ResearchAssetsManagement):
#   * the code of the last commit (git archive: the server needs no GitHub access);
#   * nk-research - the models the lab takes from the NKvanta Finance platform - at the last commit of the platform's
#     clone (NK_RESEARCH, default ../../BusinessProject/nk-platform/libs/nk-research) into REMOTE_DIR/vendor/nk-research;
#   * data/user (the settings of «Мой счёт», the stop list) and data/cache (TQBR weeks, ISS/Yahoo/CBR series, the ML
#     forecasts: the first plan then takes seconds, and a source the server cannot reach falls back to these copies);
#   * the part of server-analytic-system's data the plan reads (dividends, smart-lab reports, the share snapshots,
#     the bond portfolios, T-Invest's bond list with the broker's risk levels) into REMOTE_DIR/sas-data.
# Then it runs scripts/vps/install.sh on the server with sudo (it asks for the password there unless sudoers lets the
# user run `bash REMOTE_DIR/scripts/vps/install.sh`, `mkdir -p REMOTE_DIR` and `chown <user> REMOTE_DIR` without one).
# Run it again after a change in the lab or to refresh the dividends and reports.
set -Eeuo pipefail

VPS="${VPS:?set VPS=user@host}"
REMOTE_DIR="${REMOTE_DIR:-/opt/ResearchAssetsManagement}"
SAS_DATA="${SAS_DATA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/../server-analytic-system/data}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NK_RESEARCH="${NK_RESEARCH:-${ROOT}/../../BusinessProject/nk-platform/libs/nk-research}"
[[ -f "${NK_RESEARCH}/pyproject.toml" ]] || { echo "no nk-research at ${NK_RESEARCH}: set NK_RESEARCH=..." >&2; exit 1; }
SSH="${SSH:-ssh}"  # may carry options: SSH="ssh -i ~/.ssh/key" (rsync takes it as a string, ssh as words)
read -r -a SSH_CMD <<< "${SSH}"

log() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

cd "${ROOT}"
git diff --quiet HEAD -- src pyproject.toml scripts || log "WARNING: uncommitted changes in src/, scripts/ or pyproject.toml are NOT sent (only the last commit)"

log "Code of $(git rev-parse --short HEAD) -> ${VPS}:${REMOTE_DIR}"
"${SSH_CMD[@]}" "${VPS}" "sudo mkdir -p '${REMOTE_DIR}' && sudo chown \"\$(id -un)\" '${REMOTE_DIR}'"
git archive --format=tar HEAD src pyproject.toml scripts README.md | "${SSH_CMD[@]}" "${VPS}" "tar -x -C '${REMOTE_DIR}'"
git rev-parse HEAD | "${SSH_CMD[@]}" "${VPS}" "cat > '${REMOTE_DIR}/COMMIT'"

log "nk-research of the platform's $(git -C "${NK_RESEARCH}" rev-parse --short HEAD) -> ${REMOTE_DIR}/vendor/nk-research"
git -C "${NK_RESEARCH}" diff --quiet HEAD -- . || log "WARNING: uncommitted changes in nk-research are NOT sent (only the last commit)"
"${SSH_CMD[@]}" "${VPS}" "rm -rf '${REMOTE_DIR}/vendor/nk-research' && mkdir -p '${REMOTE_DIR}/vendor/nk-research'"
# from the clone's top: git archive run in a subdirectory keeps only that subdirectory's paths of the tree (empty here)
git -C "$(git -C "${NK_RESEARCH}" rev-parse --show-toplevel)" archive --format=tar \
  "HEAD:$(git -C "${NK_RESEARCH}" rev-parse --show-prefix)" \
  | "${SSH_CMD[@]}" "${VPS}" "tar -x -C '${REMOTE_DIR}/vendor/nk-research'"

log "Settings and cache (data/user, data/cache)"
"${SSH_CMD[@]}" "${VPS}" "mkdir -p '${REMOTE_DIR}/data/user' '${REMOTE_DIR}/data/cache' '${REMOTE_DIR}/sas-data'"
[[ -d data/user ]] && rsync -az data/user/ "${VPS}:${REMOTE_DIR}/data/user/"
rsync -az data/cache/ "${VPS}:${REMOTE_DIR}/data/cache/"

if [[ -d "${SAS_DATA}" ]]; then
  log "server-analytic-system data (${SAS_DATA})"
  rsync -az --prune-empty-dirs \
    --include='tbank_dividends.csv' --include='smartlab_financials.csv' --include='smartlab_quarterly.csv' \
    --include='shares.json' --include='bonds_data.json' --include='stock_snapshot_*/' --include='stock_snapshot_*/**' \
    --include='notebook_reports/' --include='notebook_reports/bonds/' --include='notebook_reports/bonds/portfolios/' \
    --include='notebook_reports/bonds/portfolios/*.csv' --exclude='*' \
    "${SAS_DATA}/" "${VPS}:${REMOTE_DIR}/sas-data/"
else
  log "WARNING: no ${SAS_DATA}: the plan runs without the dividends and reports (price returns, no E/P and FCF/P)"
fi

log "Installing on the server (sudo)"
"${SSH_CMD[@]}" -t "${VPS}" "sudo bash '${REMOTE_DIR}/scripts/vps/install.sh'"  # it finds REMOTE_DIR from its own path
