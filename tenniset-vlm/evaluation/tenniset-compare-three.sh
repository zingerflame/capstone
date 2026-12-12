#!/usr/bin/env bash
set -euo pipefail

# Place beside Tenniset-Commentary-Evaluation.ipynb, or pass its evaluation directory.
evaluation_dir=${1:-$(dirname -- "${BASH_SOURCE[0]}")}
if (( $# > 1 )); then echo "Usage: bash $0 [evaluation-directory]" >&2; exit 2; fi
cd -- "$evaluation_dir"
mkdir -p runs/logs
log=$(mktemp "runs/logs/tenniset-compare-three-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Log: $(pwd)/$log"
run_evaluation() {
    local python_bin=${PYTHON:-python3}
    if [[ -z ${PYTHON:-} ]] && ! command -v python3 >/dev/null; then python_bin=python; fi
    PYTHONUTF8=1 "$python_bin" -u - <<'PY'
import json
from pathlib import Path

import os
os.environ["TENNISET_COMPARE_THREE"] = "1"
mode = "compare-three"
source = Path("Tenniset-Commentary-Evaluation.ipynb")
notebook = json.loads(source.read_text(encoding="utf-8-sig"))
print(f"Running {source} in {mode} mode", flush=True)
namespace = {"__name__": "__main__"}
for number, cell in enumerate(notebook["cells"], start=1):
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    # Both Video displays refer to MP4s the preceding notebook code already saved.
    lines = []
    for line in code.splitlines():
        statement = line.strip()
        if statement == "from IPython.display import Video, display":
            continue
        for variable in ("preview", "direct_preview", "comparison_preview"):
            if statement == f"display(Video(filename=str({variable}),embed=True,width=900))":
                line = line.replace(statement, f"print('Saved video:', {variable})")
        lines.append(line)
    print(f"Executing code cell {number}", flush=True)
    exec(compile("\n".join(lines), f"{source.name}:cell-{number}", "exec"), namespace)
print("Results directory:", namespace["RUN"])
PY
}
set +e
( set -e; echo "Started $(date -u)"; run_evaluation ) 2>&1 | tee -a "$log"
statuses=("${PIPESTATUS[@]}")
status=${statuses[0]}
if (( status == 0 )); then status=${statuses[1]}; fi
echo "Finished $(date -u) with exit code $status" | tee -a "$log"
exit "$status"
