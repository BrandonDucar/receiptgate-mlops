# ReceiptGate

A small, dependency-free MLOps lifecycle tool: **versioned model registry,
evaluation gates, human-approved promotion, drift detection, rollback, and
an append-only, hash-chained audit log** — so every decision about a model
leaves a receipt you can verify later.

The core idea: a model should not reach production because a script said
so. It reaches production because it passed explicit metric gates *and* a
named human approved it for a written reason — and both facts are recorded
in a tamper-evident log. If production data drifts, you roll back to the
previously promoted version, and that rollback is a recorded decision too,
not a silent pointer flip.

Standard library only. No server, no database: the store is a plain
directory (`state.json` + `receipts.jsonl` + `artifacts/`) that diffs
cleanly in git and works anywhere Python 3.10+ runs.

## Quickstart

```bash
pip install -e .            # or just run the demo with no install:
python3 examples/demo.py
```

Demo output (deterministic, synthetic data):

```text
registered churn v1  sha256=1160b081f7b15c2f...
registered churn v2  sha256=64573e5929e24f3e...
registered churn v3-experimental (accuracy 0.871)

evaluate churn v1: PASS
evaluate churn v2: PASS
evaluate churn v3-experimental: FAIL  (accuracy=0.871 does not satisfy >= 0.9)
promote churn v3-experimental: refused (churn v3-experimental failed its latest evaluation gates; promotion refused)

promoted churn v1 -> production (approver: alice)
promoted churn v2 -> production (approver: bob); production is now v2

drift age: PSI=0.009 KS=0.037 drifted=False
drift income_k: PSI=1.450 KS=0.492 drifted=True
overall drifted: True (income_k)

rolled back: production is now v1 (status=production)

audit receipts: 10 entries, chain ok=True, head=2eb1f0fc02a24591...
```

## CLI

```bash
# Register an immutable version (artifact is copied in and SHA-256 hashed)
receiptgate --store ./store register churn v1 model.pkl \
    --metric accuracy=0.912 --metric latency_ms=140 --meta owner=team-a

# Run evaluation gates (exit code 2 if any gate fails — CI-friendly)
receiptgate --store ./store evaluate churn v1 \
    --gate accuracy>=0.90 --gate latency_ms<=200

# Human promotion: named approver + written reason are required,
# and the latest evaluation must have passed every gate
receiptgate --store ./store promote churn v1 \
    --approver alice --reason "gates pass; first production release"

# Reject a candidate (also requires approver + reason)
receiptgate --store ./store reject churn v3 \
    --approver bob --reason "trained on leaked labels"

# Drift check from JSON samples {"feature": [values...]}
# (exit code 3 when drift is detected)
receiptgate --store ./store drift churn v1 \
    --reference reference.json --current current.json

# Roll back to the previously promoted version
receiptgate --store ./store rollback churn \
    --approver alice --reason "income drift above PSI threshold"

# Inspect and audit
receiptgate --store ./store list churn
receiptgate --store ./store show churn v1
receiptgate --store ./store history
receiptgate --store ./store verify   # recompute the hash chain
```

## Python API

```python
from receiptgate import Gate, Registry

registry = Registry("./store")
registry.register("churn", "v1", artifact_path="model.pkl",
                  metadata={"owner": "team-a"},
                  metrics={"accuracy": 0.912, "latency_ms": 140})
result = registry.evaluate(
    "churn", "v1",
    [Gate.parse("accuracy>=0.90"), Gate.parse("latency_ms<=200")],
)
if result["passed"]:
    registry.promote("churn", "v1", approver="alice",
                     reason="gates pass; reviewed eval report")

report = registry.check_drift("churn", "v1", reference_samples, current_samples)
if report["drifted"]:
    registry.rollback("churn", approver="alice", reason="drift alarm")

assert registry.verify_receipts().ok
```

## How it works

```mermaid
flowchart LR
    A[register<br/>artifact + hash + metrics] --> B[evaluate<br/>metric gates]
    B -->|fail| C[stays candidate<br/>promotion refused]
    B -->|pass| D{human decision<br/>approver + reason}
    D -->|promote| E[production]
    D -->|reject| F[rejected]
    E --> G[drift check<br/>PSI / KS per feature]
    G -->|drifted| H[rollback to prior<br/>promoted version]
    H --> E
    A -.-> R[(receipts.jsonl<br/>hash-chained audit log)]
    B -.-> R
    D -.-> R
    G -.-> R
    H -.-> R
```

### Registry (`registry.py`)
Versions are immutable: re-registering an existing version is an error.
The artifact bytes are copied into `artifacts/<model>/<version>/` and
their SHA-256 is recorded in the registry state and in the audit receipt,
so "which exact bytes are in production?" always has an answer. Statuses:
`candidate`, `production`, `superseded`, `rejected`. Promotion history is
kept as a stack, which is what makes rollback exact.

### Evaluation gates (`gates.py`)
A gate is one explicit check — `accuracy>=0.90`, `latency_ms<=200`,
`error_rate<0.05`. Evaluation produces a per-gate pass/fail with reasons
plus an overall verdict, stored on the version and written as a receipt.
A missing metric fails closed. Promotion requires the *latest* evaluation
to have passed; there is no force flag.

### Human promotion (`registry.py`)
Promote, reject, and rollback each require a non-empty approver name and
a written reason. Both are stored on the version record and in the audit
log. The approver is a recorded identity string, not authentication —
pair this with your existing access control (git permissions, CI
environments, SSO) for who may run the command.

### Drift detection (`drift.py`)
Per-feature comparison of a reference sample against current production
inputs, using two complementary statistics implemented from scratch:

- **PSI (Population Stability Index)** — reference-quantile bins, comparing
  bin proportions: `sum((actual - expected) * ln(actual / expected))`.
  Conventional heuristic: < 0.10 stable, 0.10–0.20 moderate, > 0.20
  significant. It is a heuristic, not a significance test.
- **KS statistic** — the largest gap between the two empirical CDFs,
  in [0, 1].

A feature missing from either sample counts as drift. Thresholds are
configurable (`--psi-threshold`, `--ks-threshold`); every check writes a
receipt with the full per-feature report.

### Audit receipts (`receipts.py`)
Every state-changing operation appends one JSON line to `receipts.jsonl`.
Each entry contains a sequence number, timestamp, event type, payload, the
previous entry's hash, and its own SHA-256 over all of the above:

```json
{"seq": 7, "timestamp": "2026-12-14T20:15:00+00:00", "event": "model.promoted",
 "payload": {"name": "churn", "version": "v1", "approver": "alice", "reason": "..."},
 "prev_hash": "…", "hash": "…"}
```

`receiptgate verify` recomputes the whole chain and fails on any edited,
deleted, or reordered entry. This is tamper-**evident**, not tamper-proof:
someone with write access can rewrite the entire chain, so anchor the head
hash externally (release notes, a signed tag, another system) if you need
proof against that.

## Docker

```bash
docker build -t receiptgate .
docker run --rm -v "$PWD/store:/data" receiptgate list
docker run --rm receiptgate --help
```

The image runs as a non-root user with the store on the `/data` volume.
CI builds the image and smoke-tests the CLI on every push.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q        # 39 tests
python examples/demo.py    # end-to-end walkthrough
```

Tests cover registration immutability and hashing, gate parsing and
fail-closed behavior, promotion rules (no evaluation / failed gates /
missing approver or reason), rejection, rollback, PSI/KS values on known
distributions, drift reporting, receipt-chain tamper and deletion
detection, persistence across reopen, and the CLI lifecycle including exit
codes. CI runs the suite on Python 3.10–3.12 plus the demo and a Docker
build.

## Limitations (honest list)

- **Single writer.** The file store assumes one process writes at a time;
  there is no locking or transaction log beyond atomic state replacement.
  For concurrent writers, put the store behind a service or a database.
- **Approver is a string, not auth.** It records *who claimed* to approve.
  Enforce who may run promotion with your platform's access control.
- **Metrics are reported, not computed.** ReceiptGate gates on metrics you
  supply from your evaluation harness; it does not run your model. That is
  deliberate — it stays framework-agnostic — but it means gate quality is
  only as good as the harness feeding it.
- **Drift thresholds are heuristics.** PSI/KS cutoffs should be tuned per
  feature and sample size; small samples make both statistics noisy.
- **No serving.** This manages the lifecycle up to "which version is
  production"; deploying that artifact is your platform's job.

## License

MIT — see [LICENSE](LICENSE).
