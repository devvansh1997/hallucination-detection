"""On Stokes, release the submitted user-held fits per verified dataset and merge all results."""
import argparse
import importlib
import os
from pathlib import Path
import subprocess
import time
import traceback

fit = importlib.import_module("107_reader_grid_fit")
g = fit.g
GPU = {ds: ["rg-x-%s-%s" % (short, k) for k in "qli"] for ds, short in fit.SHORT.items()}
CPU = {ds: ["rg-f-%s-%s-%d" % (short, w[0], seed) for w in g.NEW[ds] for seed in fit.SEEDS]
       for ds, short in fit.SHORT.items()}


def submitted(stage, expected):
    rows = [line.split("\t") for line in (g.OUT / "jobs" / (stage + ".tsv")).read_text().splitlines()]
    jobs = dict(rows)
    names = {name for group in expected.values() for name in group}
    g.require(set(jobs) == names and len(rows) == len(set(jobs.values())) == len(names)
              and all(jid.isdecimal() for jid in jobs.values()), "invalid %s submission list" % stage)
    return jobs


def waiting(names, jobs):
    pending = {}
    for name in names:
        jid = jobs[name]
        marker = g.OUT / "jobs" / ("%s_%s.status" % (name, jid))
        if not marker.exists():
            pending[name] = jid
        else:
            g.require(marker.read_text().strip() == "0", "failed %s job %s" % (name, jid))
    return pending


def verify(ds):
    hashes = g.verify_dataset(ds, g.sc.DATA)
    g.require(len(hashes) == len(g.NEW[ds]) * len(g.READERS), "missing reader receipts")
    items = iter(hashes)
    receipts = {w: {r: next(items) for r in g.READERS} for w in g.NEW[ds]}
    if fit.gate(ds).exists():
        g.require(fit.approval(ds)["receipts"] == receipts, "changed reader receipts for " + ds)
        return
    fit.publish(fit.gate(ds), {"code": fit.signature(), "receipts": receipts})


def release(pending):
    listing = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%j|%T|%r"],
                                      text=True, timeout=60)
    live = {jid: (name, state, reason) for jid, name, state, reason in
            (line.strip().split("|", 3) for line in listing.splitlines())}
    for name, jid in pending.items():
        if jid in live:
            g.require(live[jid][0] == name, "unexpected name for job " + jid)
    for name, jid in pending.items():
        if live.get(jid) == (name, "PENDING", "JobHeldUser"):
            subprocess.run(["scontrol", "release", jid], check=True, timeout=60)
            print("released", name, jid, flush=True)


def advance(ds, gpu, cpu, verified):
    need = waiting(GPU[ds], gpu)
    if need:
        return {"stage": "extract", "remaining": len(need)}
    if ds not in verified:
        verify(ds)
        verified.add(ds)
    pending = waiting(CPU[ds], cpu)
    if pending:
        release(pending)
        return {"stage": "fit", "remaining": len(pending)}
    for w in g.NEW[ds]:
        for seed in fit.SEEDS:
            g.require(fit.part(ds, w, seed).stat().st_size > 0, "missing output " + ds)
    return {"stage": "done"}


def run():
    gpu, cpu = submitted("extract", GPU), submitted("fit", CPU)
    progress, verified = {}, set()
    path = g.OUT / "progress.json"
    deadline = time.monotonic() + 6 * 86400 - 600
    print("Tracking", len(gpu), "Newton jobs and", len(cpu), "Stokes jobs", flush=True)
    while True:
        for ds in g.NEW:
            if progress.get(ds, {}).get("stage") in ("done", "failed"):
                continue
            try:
                row = advance(ds, gpu, cpu, verified)
            except (subprocess.SubprocessError, OSError) as exc:
                row = {"stage": "retry", "reason": str(exc)}
            except Exception as exc:
                traceback.print_exc()
                row = {"stage": "failed", "reason": str(exc)}
            if progress.get(ds) != row:
                progress[ds] = row
                print(time.ctime(), ds, row, flush=True)
                fit.publish(path, progress)
        if all(x["stage"] in ("done", "failed") for x in progress.values()):
            break
        if time.monotonic() >= deadline:
            fit.publish(path, {**progress, "summary": "deadline reached with unfinished jobs"})
            raise TimeoutError("unfinished jobs, check progress.json and individual logs")
        time.sleep(180)
    g.require(all(x["stage"] == "done" for x in progress.values()), "incomplete grid, see progress.json")
    try:
        fit.merge(g.sc.DATA)
    except Exception as exc:
        fit.publish(path, {**progress, "summary": "merge failed: " + str(exc)})
        raise
    fit.publish(path, {**progress, "summary": "complete"})


def self_test():
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp, patch.object(g, "OUT", Path(tmp)):
        jobs = g.OUT / "jobs"
        jobs.mkdir()
        for stage, group in (("extract", GPU), ("fit", CPU)):
            names = [name for ds in group for name in group[ds]]
            (jobs / (stage + ".tsv")).write_text("".join("%s\t%d\n" % (n, j) for j, n in enumerate(names, 1)))
        gpu, cpu = submitted("extract", GPU), submitted("fit", CPU)
        assert len(gpu) == 12 and len(cpu) == 50
        verified = set()
        ds = g.T
        (g.OUT / ds).mkdir()
        with patch.object(g, "verify_dataset", return_value=list("abc")) as check, \
             patch.object(subprocess, "check_output") as listing, patch.object(subprocess, "run") as command:
            for name in GPU[ds]:
                assert advance(ds, gpu, cpu, verified)["stage"] == "extract"
                (jobs / ("%s_%s.status" % (name, gpu[name]))).write_text("0\n")
            check.assert_not_called()
            listing.return_value = ("1|%s|PENDING|JobHeldUser\n2|%s|RUNNING|None\n3|%s|PENDING|Priority\n"
                                    "6|%s|PENDING|JobHeldUser\n" % (*CPU[ds][:3], CPU[g.Y][0]))
            assert advance(ds, gpu, cpu, verified)["remaining"] == 5
            command.assert_called_once_with(["scontrol", "release", "1"], check=True, timeout=60)
            listing.return_value = ""
            advance(ds, gpu, cpu, verified)
            command.assert_called_once()
            check.assert_called_once()
            (jobs / ("%s_1.status" % CPU[ds][0])).write_text("1\n")
            try:
                advance(ds, gpu, cpu, verified)
            except Exception as exc:
                assert "failed rg-f-" in str(exc)
            else:
                raise AssertionError("accepted failed fit")
    print("PASS: exact job lists, dataset gate, selective release, restart and failed fit")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--run", action="store_true")
    op.add_argument("--self-test", action="store_true")
    if p.parse_args().run:
        run()
    else:
        self_test()
