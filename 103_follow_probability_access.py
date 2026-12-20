"""Workstation only. Verify one approved Newton wave and submit Stokes once, then exit.

Use existing SSH control sockets only. No timers, credentials or Python on login
nodes. A lost connection during sbatch requires manual reconciliation of the log.
"""
import argparse
import fcntl
import importlib
import json
import re
import shlex
import subprocess
import time

pilot = importlib.import_module("102_probability_access")
sc = pilot.sc
require = sc.require
REMOTE = "cd ~/Hallucination-Detection/hallucination-detection && "
SSH = ["ssh", "-n", "-o", "ControlMaster=no", "-o", "ProxyCommand=false", "-o", "BatchMode=yes",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
POLL = 600
CPU_NAMES = {"pa-fit-%s-%s" % (w[:4], s) for w in pilot.WRITERS for s in pilot.SEEDS}


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def remote(host, command, submit=False):
    """Retry read-only operations while the owner reconnects. Never repeat a live submit."""
    while True:
        try:
            p = subprocess.run(SSH + [host, REMOTE + command], stdout=subprocess.PIPE, timeout=180)
            if p.returncode == 0:
                return p.stdout
            if submit or p.returncode != 255:
                raise RuntimeError("%s command failed (%s): %s" % (host, p.returncode, p.stdout[:2000]))
        except subprocess.TimeoutExpired:
            if submit:
                raise
        log(host, "unavailable, waiting for shared SSH session")
        time.sleep(POLL)


def states(raw, jobs):
    status = {}
    for line in raw.decode().splitlines():
        jid, name, state, code = line.split("|")
        require(jobs.get(name) == jid, "unexpected Slurm ID or job name: " + line)
        if state == "COMPLETED":
            require(code == "0:0", "nonzero exit: " + line)
        else:
            require(state in ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED"),
                    "stopping on Slurm status: " + line)
        status[name] = state
    return status


def wait_for(host, jobs):
    require(jobs and all(re.fullmatch(r"[0-9]+", i) for i in jobs.values()), "invalid job IDs")
    cmd = 'sacct -nXP -u "$USER" -j %s -o JobIDRaw,JobName,State,ExitCode' % ",".join(jobs.values())
    previous = None
    while True:
        status = states(remote(host, cmd), jobs)
        if status != previous:
            log(host, jobs, status)
            previous = status
        if len(status) == len(jobs) and all(s == "COMPLETED" for s in status.values()):
            return
        time.sleep(POLL)


def download(host, path):
    """Fetch a single small, atomically published result. Never replace a different local run."""
    rel = shlex.quote(str(path.relative_to(sc.ROOT)))
    data = remote(host, "cat " + rel)
    require(data.startswith(b"PK"), "missing NPZ: %s" % path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(path.read_bytes() == data, "conflicting local copy: %s" % path)
    else:
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.rename(path)


def receipt(output):
    pairs = re.findall(r"^(pa-fit-[a-z]+-\d+) -> (\d+)(?:;[^ \n]+)?$", output, re.M)
    jobs = dict(pairs)
    require(set(jobs) == CPU_NAMES and len(pairs) == len(set(jobs.values())) == len(CPU_NAMES),
            "partial submission, reconcile with Stokes before resuming: " + output)
    return jobs


def follow(jobs):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sc.ROOT, text=True).strip()
    start = {"newton": jobs, "revision": revision, "code": pilot.signature()}
    record = sc.OUT / "run.json"
    if record.exists():
        require(json.loads(record.read_text()) == start, "a different run is present")
    else:
        record.write_text(json.dumps(start, indent=2))
    log("following", jobs, revision)
    wait_for("newton", jobs)
    for m in pilot.WRITERS:
        download("newton", sc.score_path(sc.OUT, m))
    _, man, digests = sc.load_inputs(sc.ROOT.parent / "data-local", sc.ROOT.parent / "cluster_results/provenance_v3")
    _, hashes = sc.verified(sc.OUT, man, digests)
    log("verified both score files", hashes)

    # A local receipt separates polling from the only non-repeatable operation.
    stamp = sc.OUT / "stokes.txt"
    if not stamp.exists():
        require(pilot.signature() == start["code"], "local pilot scripts changed")
        pull = ('test "$(git branch --show-current)" = main && '
                'test "$(git ls-remote origin refs/heads/main | cut -f1)" = %s && '
                'git pull --ff-only && test "$(git rev-parse HEAD)" = %s && '
                'git diff --quiet HEAD -- "*.py" "*.sh" config.yaml slurm/rebuttal_stage.slurm' %
                (revision, revision))
        log(remote("stokes", pull).decode().strip())
        cmd = "bash submit_probability_access.sh fit " + " ".join(hashes[m] for m in pilot.WRITERS)
        plan = remote("stokes", "DRY=1 " + cmd).decode()
        log(plan)
        require(plan.count("sbatch ") == len(CPU_NAMES), "unexpected plan, check for previous outputs")
        guard = ('test "$(git rev-parse HEAD)" = %s && '
                 'active=$(squeue -h -u "$USER" -o %%j) && '
                 '! echo "$active" | grep -q "^pa-fit-" && ' % revision)
        # An empty receipt means the outcome is unknown. Fail closed even after a process restart.
        stamp.touch(exist_ok=False)
        output = remote("stokes", guard + cmd, submit=True).decode()
        stamp.write_text(output)
        log(output)
    cpu = receipt(stamp.read_text())
    log("Stokes submission confirmed, stopping", cpu)


def self_test():
    names = sorted(CPU_NAMES)
    jobs = receipt("\n".join("%s -> %d" % (n, i) for i, n in enumerate(names, 1)))
    assert states(b"1|pa-score-qwen|PENDING|0:0", {"pa-score-qwen": "1"}) == {"pa-score-qwen": "PENDING"}
    assert len(states(("\n".join("%s|%s|COMPLETED|0:0" % (j, n) for n, j in jobs.items())).encode(), jobs)) == 10
    for fn in (lambda: receipt("pa-fit-qwen-42 -> 12"),
               lambda: states(b"1|q|FAILED|1:0", {"q": "1"}),
               lambda: states(b"1|q|COMPLETED|1:0", {"q": "1"}),
               lambda: states(b"2|q|COMPLETED|0:0", {"q": "1"})):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("accepted invalid job status")
    print("PASS: queue states, IDs, exit codes and complete receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--jobs", nargs=2, metavar=("QWEN_ID", "LLAMA_ID"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        sc.OUT.mkdir(parents=True, exist_ok=True)
        with (sc.OUT / "follow.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            follow(dict(zip(("pa-score-qwen", "pa-score-llam"), args.jobs)))
