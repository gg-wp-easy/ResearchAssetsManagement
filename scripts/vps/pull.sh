#!/usr/bin/env bash
# Run on your computer: brings the server's records home, for `ram forward` and the site («Мой счёт» → «Проверка вперёд»).
#
#   VPS=user@host bash scripts/vps/pull.sh
#
#   * REMOTE_DIR/data/forward/journal.json - the forward test's journal the daily plan writes (forward.py) -> data/forward/;
#   * BOT_DIR/state/plan_fills.jsonl - the bot's record of every order of the plan (the fills against the model's costs)
#     -> data/forward/plan_fills.jsonl.
# The server's journal is the record: do not run `ram forward --record` on this copy (the next pull overwrites it).
set -Eeuo pipefail

VPS="${VPS:?set VPS=user@host}"
REMOTE_DIR="${REMOTE_DIR:-/opt/ResearchAssetsManagement}"
BOT_DIR="${BOT_DIR:-/opt/trade-t-bot}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH="${SSH:-ssh}"  # may carry options: SSH="ssh -i ~/.ssh/key"

mkdir -p "${ROOT}/data/forward"
rsync -az -e "${SSH}" "${VPS}:${REMOTE_DIR}/data/forward/journal.json" "${ROOT}/data/forward/journal.json" \
  && echo "journal.json <- ${VPS}:${REMOTE_DIR}/data/forward/" \
  || echo "no journal on the server yet (the plan writes it from its next run after push.sh)"
rsync -az -e "${SSH}" "${VPS}:${BOT_DIR}/state/plan_fills.jsonl" "${ROOT}/data/forward/plan_fills.jsonl" \
  && echo "plan_fills.jsonl <- ${VPS}:${BOT_DIR}/state/" \
  || echo "no plan_fills.jsonl yet (the bot writes it on the first execution of the plan)"
echo "Then: .venv/bin/ram forward"
