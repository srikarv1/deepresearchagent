# Strict 10K DRB and DRG experiment

The primary grid has 120 reports: two benchmarks, six arms per benchmark,
and ten existing evaluation queries per arm. Each report has one seed
and a 10,000-unit research budget (input + 5 × output). Writer usage and
local BC/DPO orchestration are excluded. Prompted Sol orchestration counts.
Force-full preserves historical continuation behavior. The controller can
still deny a request that cannot fit.

Arms: `none`, `extractive`, `prompted`, `prompted_scores`, `bc`, `dpo`.
Both benchmarks use Sol for research and writing, depth 3, breadth 4,
concurrency 1, and a 50K retained-context setting. The writer targets
3,000 words, has a 250K input limit, and has rewrites disabled.

Use an isolated Python 3.13 environment with ADR and the pinned experimental
GPT Researcher checkout installed. Keep credentials in a private, ignored
`.env` file. The companion GPT Researcher branch is
`codex/extreme-budget` on the WilliamOdinson fork. The handoff pin is
`5de45da24049fbd69b880d8d14c10d8484b01161`. Record the actual commit with each run.

## Teammate setup

Run these commands in Bash. Set `bench=drb` for the DRB checkout or
`bench=drg` for DRG. Use a separate checkout and environment for each.

```bash
bench=drg
git clone --branch "codex/extreme-$bench" \
  https://github.com/srikarv1/deepresearchagent.git "deepresearchagent-extreme-$bench"
cd "deepresearchagent-extreme-$bench"
git clone --branch codex/extreme-budget \
  https://github.com/WilliamOdinson/gpt-researcher.git third_party/gpt-researcher
git -C third_party/gpt-researcher switch --detach 5de45da24049fbd69b880d8d14c10d8484b01161
python3.13 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]' -e third_party/gpt-researcher
```

Supply `AZURE_OPENAI_API_KEY` and `SOL_BASE_URL` in the private `.env`.
DRG also requires `DEEPRESEARCHGYM_API_KEY`. DRB requires `TAVILY_KEYS_CSV`
pointing to a readable private key file or `TAVILY_API_KEY`. Set `chmod 600 .env`.
Use the study's dependency versions when reproducing results. The pilot
environment used Python 3.13.5, `openai==3.60.0`,
`langchain-openai==1.8.5`, and `tiktoken==0.14.0`.

## Offline and live validation

The focused offline suite passed **45 tests with zero attempted network
calls** in the validation run with sockets and DNS blocked. To select the
same tests:

```bash
(cd third_party/gpt-researcher &&
  PYTHONDONTWRITEBYTECODE=1 ../../.venv/bin/python -m pytest -p no:cacheprovider -q \
    tests/test_strict_research_budget.py tests/test_strict_research_lifecycle.py \
    tests/test_llm_flex_retries.py tests/skills/test_deep_research_research_budget.py \
    tests/test_orchestration_learned.py)
```

The updated no-pruning DRG pilot (170566) spent **9,249/10,000** weighted
research units with zero overshoot and zero uncertain spend. It reached
one policy checkpoint, retained all 20 evidence items, and generated a
2,892-word report body.

The updated DRB pilot (61) spent **8,589/10,000**, also with zero overshoot
and zero uncertain spend. Planning returned on its first 600-token
attempt and root generation produced four queries. Agent selection then
returned empty at its 263-token allowance. No branch completed, the
policy checkpoint was not reached, and the run saved a no-source
fallback without calling the writer. Agent selection is the remaining
observed bottleneck in that diagnostic.

The latest DRB no-pruning pilot (61) spent **8,894/10,000** weighted
units, with zero overshoot and zero uncertain spend. It reached one
checkpoint, completed one branch at depth 1, retained all 15 trajectory
evidence items, and generated a 2,804-word sourced report. Agent selection
succeeded on its first attempt, so the Default Agent fallback was **not
invoked**. The offline suite exercises both the strict fallback after an
empty selection response and legacy retry behavior. The latest pilot
artifacts are kept locally under `runs/extreme_drb_pilot_10k_v3`.

## Validation pilots

From the corresponding experimental worktree:

```sh
BENCH=drg bash scripts/extreme_budget_run.sh pilot  # query 170566
BENCH=drb bash scripts/extreme_budget_run.sh pilot  # query 61
```

Each command schedules one no-pruning report under
`runs/extreme_<bench>_pilot_10k_v2`. Use `DRYRUN=1` for a non-writing
check. The live pilot requires approval. No judge, tuning run, or adapter
workload is scheduled by these commands.

## Primary grid

`BENCH=<bench> WRITER_MAX_INPUT_TOKENS=250000 bash scripts/extreme_budget_run.sh`
targets `runs/extreme_<bench>_v1`. The new 10K study uses the documented
`prompted_scores` policy defaults in both benchmarks:
`GR_PROMPTED_KEEP_THRESHOLD=6` and `GR_PROMPTED_STOP_THRESHOLD=3`.
The historical protocol fitted thresholds on separate development queries.
Neither the fitted values nor the source calibration trajectories survived.
The 10K launcher pins and validates these defaults and requires no
`thresholds.env` or calibration run. The pair is recorded in the arm's
`rollouts_config.json` and each trajectory's `final_stats.orchestration`.
BC/DPO require the existing
`pilot-bc-teacher` and `pilot-dpo-teacher` serving endpoint.

Record valid no-source fallbacks and whether a policy checkpoint was reached.
Invalid strict runs stay on disk and are excluded from aggregate comparisons.
In attempt telemetry, `outcome` describes the response while `usage_status`
describes accounting. Confirmed empty responses contribute to estimated cost.

The 10K diagnostics showed high reservation-to-input ratios and expensive
planning retries. Strict planning now deterministically fits evidence to
target 600 completion tokens on the first attempt. After an empty response,
one additional attempt is eligible only if removing more evidence permits
a higher completion allowance within the remaining budget. Planning can
continue with the original query if no usable follow-up plan is produced.
The byte-based reservation rule, reasoning settings and completion floors
continue to apply identically across both benchmarks and all arms.

## Serve the existing adapters on a Colab A100

Open `notebooks/pilot_teacher_bc_dpo_gym.ipynb` on an A100 GPU runtime.
Use only the serving and tunnel steps below. The notebook's historical
serving cell installs `vllm` without a version pin. Record the installed
version and the checkpoint paths for the matched runs. Confirm that the
checkpoint directories are the intended existing adapters before serving.

Run `%pip install -q vllm` in a Colab cell, then run:

```python
from getpass import getpass
from pathlib import Path
from google.colab import drive
import json, os, subprocess, time
import requests
import torch

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
subprocess.run(["vllm", "--version"], check=True)

drive.mount("/content/drive")
base = "Qwen/Qwen2.5-7B-Instruct"
root = Path("/content/drive/MyDrive/pilot_bc/adapters")
bc = root / "qwen25-7b-pilot-bc-gym-teacher"
dpo = root / "qwen25-7b-pilot-dpo-gym-teacher-v2"
if (dpo / "policy" / "adapter_config.json").is_file():
    dpo = dpo / "policy"
for path in (bc, dpo):
    config = json.loads((path / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == base and config["r"] <= 16
    assert (path / "adapter_model.safetensors").is_file()
key = getpass("Enter a dedicated temporary serving token: ")
assert key.strip()
env = dict(os.environ, VLLM_API_KEY=key)
adapters = [
    json.dumps({"name": name, "path": str(path), "base_model_name": base})
    for name, path in (("pilot-bc-teacher", bc), ("pilot-dpo-teacher", dpo))
]
with open("/content/vllm.log", "w") as log:
    server = subprocess.Popen(
        ["vllm", "serve", base, "--enable-lora", "--lora-modules", *adapters,
         "--max-loras", "2", "--max-lora-rank", "16", "--max-model-len", "16384",
         "--dtype", "bfloat16", "--gpu-memory-utilization", "0.90",
         "--host", "127.0.0.1", "--port", "8000"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
headers = {"Authorization": f"Bearer {key}"}
for _ in range(120):
    if server.poll() is not None:
        raise RuntimeError("Serving failed. Inspect /content/vllm.log privately.")
    try:
        r = requests.get("http://127.0.0.1:8000/v1/models", headers=headers, timeout=5)
        if r.ok and {"pilot-bc-teacher", "pilot-dpo-teacher"} <= {
            model["id"] for model in r.json()["data"]
        }:
            break
    except requests.RequestException:
        pass
    time.sleep(5)
else:
    raise RuntimeError("Both adapter aliases must be ready before opening a tunnel.")
assert requests.get("http://127.0.0.1:8000/v1/models", timeout=5).status_code in (401, 403)
```

Open the tunnel in a separate Colab cell after the authenticated local
checks above pass:

```python
import re
from urllib.request import urlretrieve

binary = Path("/content/cloudflared")
if not binary.exists():
    urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", binary)
    binary.chmod(0o700)
tunnel_log = Path("/content/cloudflared.log")
with tunnel_log.open("w") as log:
    tunnel = subprocess.Popen(
        [str(binary), "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate"],
        stdout=log, stderr=subprocess.STDOUT,
    )
for _ in range(60):
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tunnel_log.read_text())
    if match:
        print("Set GR_ORCH_LLM_BASE_URL to", match.group(0) + "/v1")
        break
    if tunnel.poll() is not None:
        raise RuntimeError("Tunnel exited. Inspect its log privately.")
    time.sleep(1)
else:
    raise RuntimeError("Tunnel URL not ready.")
```

In each laptop checkout's private `.env`, set `GR_ORCH_LLM_BASE_URL` to
the printed URL and `GR_ORCH_LLM_API_KEY` to the temporary token. Verify
the two aliases from a laptop checkout:

```bash
.venv/bin/python - <<'PY'
import json
from urllib.request import Request, urlopen
from dotenv import dotenv_values

cfg = dotenv_values(".env")
request = Request(cfg["GR_ORCH_LLM_BASE_URL"].rstrip("/") + "/models",
                  headers={"Authorization": "Bearer " + cfg["GR_ORCH_LLM_API_KEY"]})
with urlopen(request, timeout=30) as response:
    models = {row["id"] for row in json.load(response)["data"]}
assert {"pilot-bc-teacher", "pilot-dpo-teacher"} <= models
print("Both adapter aliases available.")
PY
```

Use a fresh token for the session and shut down the tunnel and server
when finished (`tunnel.terminate(); server.terminate()` in Colab).
The launcher stores extra environment
settings in its local rollout configuration, so keep these run directories
private and redact them before sharing.

## Matched six-method pilots

Run only after approval and endpoint verification. These are generation
commands, one query and one seed for each of the six methods. The same
commands resume in place and skip completed report artifacts, including
no-source fallbacks. Keep the same code, adapter checkpoints and settings
when resuming. The roots below are separate from earlier diagnostics.

```bash
base="$HOME/Desktop/capstone"
(
  cd "$base/deepresearchagent-extreme-drg" || exit
  umask 077
  EXTREME_PRIMARY=1 BENCH=drg QUERIES=170566 BUDGETS=10000 JOBS=1 STOPPERS='' \
    ARMS='none extractive prompted prompted_scores bc dpo' \
    CONTEXT_BUDGET=50000 WRITER_MAX_INPUT_TOKENS=250000 \
    ROOT=runs/extreme_drg_matched_10k_v1 bash scripts/clean_run.sh extreme
)
(
  cd "$base/deepresearchagent-extreme-drb" || exit
  umask 077
  EXTREME_PRIMARY=1 BENCH=drb QUERIES=61 BUDGETS=10000 JOBS=1 STOPPERS='' \
    ARMS='none extractive prompted prompted_scores bc dpo' \
    CONTEXT_BUDGET=50000 WRITER_MAX_INPUT_TOKENS=250000 \
    ROOT=runs/extreme_drb_matched_10k_v1 bash scripts/clean_run.sh extreme
)
```

Add `DRYRUN=1` to preview each command offline. Both use strict mode, the
frozen nested commit, and the documented score defaults. The commands
schedule no tuning or evaluation.
