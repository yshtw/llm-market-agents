#!/usr/bin/env python3
"""gpuq: a small FIFO GPU job queue for one shared multi-GPU box (stdlib only, python >= 3.8).

    gpuq.py submit --name N [--needs vllm|gpu|none] [--gpus K] [--min-mem-gb G]
                   [--after ID ...] [--cwd DIR] -- <command...>
    gpuq.py daemon [--allow-name SUBSTR ...]     # scheduler loop (run it in tmux)
    gpuq.py stop-daemon
    gpuq.py status | list | logs ID [-n 50] [--vllm|--supervisor] | cancel ID ... | retry ID ...
    gpuq.py with-models -- <run script> --config X ...   # used by run_with_models.sh

Design, and why:
- One record per job, <home>/jobs/<id>_<name>/job.json, created at submit and kept for the
  job's whole life next to its logs. Every read-modify-write happens under one flock and
  every write is atomic (tmp + rename), so the daemon, the per-job supervisors and the CLI
  never lose each other's updates and a reader never sees half a file.
- The daemon only decides what starts where. Each started job gets its own detached
  supervisor process (`_supervise`, own session) that owns the job's processes: it
  re-checks the card right before launch, starts vLLM if asked, runs the command, stops
  everything and waits for the card's memory to be released. Supervisors do not need the
  daemon, so restarting the daemon never touches a running job; on every tick the daemon
  re-adopts live supervisors and, for a dead one, stops that job's leftover process groups
  and marks it failed. A job whose command was started is never started again by itself;
  only an explicit `retry` re-queues it.
- Shared machine: a card is used only when its name is allowed (24 GB class), it has no
  compute process, uses < 300 MiB and no job of ours holds it. We only ever signal process
  groups we created (setsid), after checking that the group's leader is still the very
  process we recorded (pid + start time) and only signalling groups whose members are
  owned by our uid. Nothing here ever looks up processes by name.
"""

import argparse
import fcntl
import http.client
import json
import os
import pwd
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

ME = os.getuid()
THIS = Path(__file__).resolve()

QUEUED, STARTING, RUNNING = "queued", "starting", "running"
DONE, FAILED, CANCELLED = "done", "failed", "cancelled"
ACTIVE = (STARTING, RUNNING)
FINAL = (DONE, FAILED, CANCELLED)
# STARTING -> QUEUED: the supervisor backed off before anything was started (card got busy).
# FINAL -> QUEUED: only through an explicit `retry`.
TRANSITIONS = {
    QUEUED: {STARTING, CANCELLED},
    STARTING: {QUEUED, RUNNING, FAILED, CANCELLED},
    RUNNING: {DONE, FAILED, CANCELLED},
    DONE: {QUEUED}, FAILED: {QUEUED}, CANCELLED: {QUEUED},
}
DEFAULT_CARD_NAMES = ("3090", "4090", "A5000")    # 24 GB cards; the 11 GB 2080 Ti is excluded
CARD_RANK = ("4090", "3090", "A5000")              # preferred first when several are idle
LOGS = {"stdout": "stdout.log", "vllm": "vllm.log", "supervisor": "supervisor.log"}


# ---------------------------------------------------------------------------- settings

@dataclass
class Cfg:
    """Paths and timings. Read from GPUQ_* env vars so that the supervisor subprocesses and
    the tests see the same settings as the process that started them."""
    home: Path                      # runtime state: jobs/, daemon.json, daemon.log, reserved
    repo: Path                      # default cwd of jobs; serve_vllm.sh and configs/ live here
    workdir: Path                   # local-disk workspace with venv/ and hf/
    smi: list                       # nvidia-smi command (tests point it at a fake)
    vllm_cmd: str                   # server command template: {repo} {index} {uuid} {port}
    base_port: int = 8741
    tick: float = 20.0              # daemon loop period
    poll: float = 2.0               # supervisor poll period
    health_timeout: float = 600.0   # vLLM must answer /health within this
    term_wait: float = 60.0         # SIGTERM grace before SIGKILL
    release_tries: int = 24         # card-release checks after stopping (x release_wait)
    release_wait: float = 5.0
    idle_mib: int = 300             # a card using this much or more is not idle

    @classmethod
    def from_env(cls) -> "Cfg":
        env = os.environ.get
        cfg = cls(home=Path(env("GPUQ_HOME", "~/bazaar_runs")).expanduser(),
                  repo=Path(env("GPUQ_REPO", "~/bazaar")).expanduser(),
                  workdir=Path(env("GPUQ_WORKDIR", "/tmp/bazaar")),
                  smi=shlex.split(env("GPUQ_SMI", "nvidia-smi")),
                  vllm_cmd=env("GPUQ_VLLM_CMD",
                               "bash {repo}/training/infra/serve_vllm.sh {index} {port}"))
        for name in ("base_port", "tick", "poll", "health_timeout", "term_wait",
                     "release_tries", "release_wait", "idle_mib"):
            value = env("GPUQ_" + name.upper())
            if value is not None:
                setattr(cfg, name, type(getattr(cfg, name))(value))
        return cfg


def now() -> float:
    return time.time()


def log_line(msg: str) -> str:
    return f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"


# ---------------------------------------------------------------------------- GPUs

class SmiError(RuntimeError):
    pass


@dataclass
class Gpu:
    index: int
    uuid: str
    name: str
    used_mib: int
    total_mib: int
    apps: list = field(default_factory=list)      # [(pid, used_mib)] compute processes

    def free(self, idle_mib: int) -> bool:
        """No compute process at all and (almost) no memory in use."""
        return not self.apps and self.used_mib < idle_mib

    def short(self) -> str:
        return f"{self.index}:{self.name.replace('NVIDIA ', '').replace('GeForce ', '')}"


GPU_QUERY = ["--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"]
APP_QUERY = ["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]


def _mib(text: str) -> int:
    """'[N/A]' or garbage counts as a huge number, i.e. 'busy', never as 'free'."""
    try:
        return int(float(text))
    except ValueError:
        return 1 << 30


def parse_smi(gpu_csv: str, apps_csv: str) -> list:
    """Cards from the two nvidia-smi CSV queries (GPU_QUERY, APP_QUERY), sorted by index."""
    gpus = {}
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and parts[0].isdigit():
            gpus[parts[1]] = Gpu(int(parts[0]), parts[1], parts[2], _mib(parts[3]), _mib(parts[4]))
    for line in apps_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] in gpus:
            pid = int(parts[1]) if parts[1].isdigit() else -1
            gpus[parts[0]].apps.append((pid, _mib(parts[2]) if len(parts) > 2 else 0))
    return sorted(gpus.values(), key=lambda g: g.index)


def query_smi(cfg: Cfg) -> list:
    outputs = []
    for query in (GPU_QUERY, APP_QUERY):
        try:
            r = subprocess.run(cfg.smi + query, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SmiError(f"nvidia-smi failed: {exc}") from exc
        if r.returncode != 0:
            raise SmiError(f"nvidia-smi exited {r.returncode}: {r.stderr.strip()[:200]}")
        outputs.append(r.stdout)
    return parse_smi(*outputs)


def idle_cards(gpus: list, names, claimed: set, reserved: set, idle_mib: int) -> list:
    """Cards a new job may take: allowed model name, free, not held by one of our jobs and
    not reserved by the operator (by index or uuid)."""
    return [g for g in gpus
            if any(n.lower() in g.name.lower() for n in names) and g.free(idle_mib)
            and g.uuid not in claimed and g.uuid not in reserved and str(g.index) not in reserved]


def rank_cards(gpus: list) -> list:
    """Best cards first (CARD_RANK order, unknown names last), then by index."""
    def key(g):
        r = next((i for i, n in enumerate(CARD_RANK) if n.lower() in g.name.lower()), len(CARD_RANK))
        return (r, g.index)
    return sorted(gpus, key=key)


def read_max_cards(cfg: Cfg):
    """<home>/max_cards: the most cards our jobs may hold at once (missing/empty: no limit).
    Read every tick, so the cap can be changed without restarting the daemon."""
    try:
        text = (cfg.home / "max_cards").read_text().split("#")[0].strip()
    except FileNotFoundError:
        return None
    return int(text) if text else None


def read_reserved(cfg: Cfg) -> set:
    """<home>/reserved: one GPU index or uuid per line, for cards the operator uses by hand."""
    try:
        text = (cfg.home / "reserved").read_text()
    except FileNotFoundError:
        return set()
    return {line.split("#")[0].strip() for line in text.splitlines()} - {""}


# ---------------------------------------------------------------------------- processes

@dataclass(frozen=True)
class Proc:
    pid: int
    pgid: int
    uid: int
    start: str


def ps_table() -> dict:
    """Every live (non-zombie) process: pid -> Proc. The start time makes (pid, start) a
    unique identity, so a recycled pid is never mistaken for one of ours."""
    r = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,uid=,stat=,lstart="], capture_output=True,
                       text=True, env={**os.environ, "LC_ALL": "C"})
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"ps failed: {r.stderr.strip()[:200]}")
    procs = {}
    for line in r.stdout.splitlines():
        f = line.split(None, 4)
        if len(f) == 5 and not f[3].startswith("Z"):
            procs[int(f[0])] = Proc(int(f[0]), int(f[1]), int(f[2]), " ".join(f[4].split()))
    return procs


def proc_record(pid: int) -> dict:
    """Identity of a process we just started: {pid, start}."""
    p = ps_table().get(pid)
    return {"pid": pid, "start": p.start if p else None}


def alive(rec, procs=None) -> bool:
    """Is the recorded process still the very process we started?"""
    if not rec or not rec.get("start"):
        return False
    p = (procs if procs is not None else ps_table()).get(rec["pid"])
    return p is not None and p.uid == ME and p.start == rec["start"]


def group_members(rec, procs=None) -> list:
    """Our live processes in the process group we created with setsid (pgid = leader pid).
    While any member lives the kernel does not reuse that pid, so if the leader pid now
    belongs to a different process, our group is gone."""
    if not rec:
        return []
    procs = procs if procs is not None else ps_table()
    leader = procs.get(rec["pid"])
    if leader is not None and (leader.uid != ME or leader.start != rec.get("start")):
        return []
    return [p for p in procs.values() if p.pgid == rec["pid"] and p.uid == ME]


def stop_group(rec, wait: float, say, popen=None) -> bool:
    """SIGTERM our process group, wait up to `wait` s, then SIGKILL. True when it is gone."""
    for sig, limit in ((signal.SIGTERM, wait), (signal.SIGKILL, 10.0)):
        members = group_members(rec)
        if not members:
            return True
        say(f"{sig.name} -> our process group {rec['pid']} ({len(members)} processes)")
        try:
            os.killpg(rec["pid"], sig)
        except ProcessLookupError:
            return True
        except PermissionError as exc:
            say(f"cannot signal group {rec['pid']}: {exc}")
            return False
        deadline = now() + limit
        while now() < deadline:
            if popen is not None:
                popen.poll()                     # reap our direct child so it is not a zombie
            if not group_members(rec):
                return True
            time.sleep(0.5)
    return not group_members(rec)


def owner(pid: int, procs: dict) -> str:
    p = procs.get(pid)
    if p is None:
        return "unknown user (pid not visible)"
    try:
        return pwd.getpwuid(p.uid).pw_name
    except KeyError:
        return f"uid {p.uid}"


# ---------------------------------------------------------------------------- job store

@contextmanager
def locked(cfg: Cfg):
    """The one lock for every read-modify-write of job records."""
    cfg.home.mkdir(parents=True, exist_ok=True)
    with open(cfg.home / ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def write_json(path: Path, data) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def job_dir(cfg: Cfg, job: dict) -> Path:
    return cfg.home / "jobs" / job["dir"]


def load_jobs(cfg: Cfg) -> dict:
    jobs = {}
    for path in sorted((cfg.home / "jobs").glob("*/job.json")):
        try:
            job = json.loads(path.read_text())
        except (OSError, ValueError):
            continue                           # a stray file must not stop the scheduler
        jobs[job["id"]] = job
    return jobs


def save_job(cfg: Cfg, job: dict) -> None:
    write_json(job_dir(cfg, job) / "job.json", job)


def get_job(cfg: Cfg, jid: int) -> dict:
    job = load_jobs(cfg).get(jid)
    if job is None:
        raise SystemExit(f"no job {jid}")
    return job


def transition(job: dict, state: str, **fields) -> None:
    """Move a job along the state machine (TRANSITIONS); anything else is a bug."""
    if state not in TRANSITIONS[job["state"]]:
        raise ValueError(f"job {job['id']}: illegal transition {job['state']} -> {state}")
    job["state"] = state
    job["history"].append([state, now()])
    job.update(fields)


def mutate(cfg: Cfg, jid: int, fn) -> dict:
    """Apply fn(job) to the current record under the lock and save it."""
    with locked(cfg):
        job = get_job(cfg, jid)
        fn(job)
        save_job(cfg, job)
        return job


def submit(cfg: Cfg, name: str, cmd: list, needs: str = "gpu", gpus: int = 1,
           min_mem_gb: float = 20, after=(), cwd=None) -> dict:
    if not cmd:
        raise SystemExit("give the command after --")
    if needs == "none":
        gpus = 0
    elif gpus < 1:
        raise SystemExit("--gpus must be >= 1")
    if needs == "vllm" and gpus != 1:
        raise SystemExit("--needs vllm serves one replica on one card: use --gpus 1")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:40] or "job"
    with locked(cfg):
        jobs = load_jobs(cfg)
        missing = [a for a in after if a not in jobs]
        if missing:
            raise SystemExit(f"--after: no such job(s) {missing}")
        jid = max(jobs, default=0) + 1
        job = {"id": jid, "name": safe, "dir": f"{jid:04d}_{safe}", "needs": needs, "gpus": gpus,
               "min_mem_gb": min_mem_gb, "after": list(after), "cmd": list(cmd),
               "cwd": str(Path(cwd).expanduser() if cwd else cfg.repo), "state": QUEUED,
               "history": [[QUEUED, now()]], "seq": now(), "attempt": 1, "submitted_at": now()}
        job.update(fresh_runtime())
        job_dir(cfg, job).mkdir(parents=True)
        save_job(cfg, job)
    return job


def fresh_runtime() -> dict:
    """The per-attempt fields, as they are before an attempt starts."""
    return {"cards": [], "port": None, "pids": {}, "exit_code": None, "launched_at": None,
            "started_at": None, "finished_at": None, "reason": "", "phase": "",
            "release": "", "cancel_requested": False}


# ---------------------------------------------------------------------------- scheduling

def dead_dependency(job: dict, jobs: dict):
    """The first dependency that ended without success, or None."""
    for dep in job["after"]:
        if jobs.get(dep, {}).get("state") in (FAILED, CANCELLED):
            return dep
    return None


def plan(jobs: dict, idle: list) -> list:
    """What to start now, FIFO by submission: [(job, [Gpu, ...])].

    A job is ready when every --after job is done (exit 0). Jobs that need no GPU start as
    soon as they are ready. GPU jobs are strictly first come first served: once a ready GPU
    job cannot get its cards, no later GPU job may take a card, so a K-card job is never
    starved by a stream of 1-card jobs."""
    free, out, blocked = list(idle), [], False
    for job in sorted((j for j in jobs.values() if j["state"] == QUEUED),
                      key=lambda j: (j["seq"], j["id"])):
        if any(jobs.get(d, {}).get("state") != DONE for d in job["after"]):
            continue
        if job["needs"] == "none":
            out.append((job, []))
            continue
        if blocked:
            continue
        fit = [g for g in free if g.total_mib >= job["min_mem_gb"] * 1024]
        if len(fit) < job["gpus"]:
            blocked = True
            continue
        take = fit[:job["gpus"]]
        free = [g for g in free if g not in take]
        out.append((job, take))
    return out


def claimed_cards(jobs: dict) -> set:
    return {c["uuid"] for j in jobs.values() if j["state"] in ACTIVE for c in j["cards"]}


def port_in_use(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
    except OSError:
        return True
    return False


def pick_port(base: int, taken: set, in_use=port_in_use, span: int = 200) -> int:
    """First port from `base` that no job of ours holds and nobody listens on."""
    for port in range(base, base + span):
        if port not in taken and not in_use(port):
            return port
    raise RuntimeError(f"no free port in {base}..{base + span - 1}")


def reap_dead(cfg: Cfg, job: dict, say) -> None:
    """A job whose supervisor is gone: stop whatever of it is still running, then close it."""
    for key in ("command", "server"):
        rec = job["pids"].get(key)
        if group_members(rec):
            stop_group(rec, cfg.term_wait, say)

    def close(j):
        if j["state"] in ACTIVE and not alive(j["pids"].get("supervisor")):
            if j["cancel_requested"]:
                transition(j, CANCELLED, finished_at=now(), phase="", reason="cancelled by user")
            else:
                transition(j, FAILED, finished_at=now(), phase="",
                           reason="supervisor died; leftover processes stopped")
    mutate(cfg, job["id"], close)


# ---------------------------------------------------------------------------- daemon

class Daemon:
    def __init__(self, cfg: Cfg, allow_names=(), say=None):
        self.cfg = cfg
        self.names = tuple(DEFAULT_CARD_NAMES) + tuple(allow_names)
        self.say = say or self._log
        self.children = []               # supervisor Popen objects, polled to reap zombies
        self.adopted = set()
        self.stopping = False

    def _log(self, msg: str) -> None:
        line = log_line(msg)
        print(line, flush=True)
        with open(self.cfg.home / "daemon.log", "a") as fh:
            fh.write(line + "\n")

    def tick(self) -> None:
        cfg = self.cfg
        self.children = [p for p in self.children if p.poll() is None]
        try:
            procs = ps_table()
        except RuntimeError as exc:
            self.say(f"skipping tick: {exc}")
            return
        # 1. Re-adopt live supervisors, clean up after dead ones.
        for job in load_jobs(cfg).values():
            if job["state"] not in ACTIVE:
                continue
            sup = job["pids"].get("supervisor")
            if alive(sup, procs):
                if job["id"] not in self.adopted:
                    self.adopted.add(job["id"])
                    self.say(f"job {job['id']} {job['name']}: {job['state']}, supervisor pid "
                             f"{sup['pid']} alive (adopted)")
            else:
                self.say(f"job {job['id']} {job['name']}: supervisor gone; cleaning up")
                reap_dead(cfg, job, self.say)
        # 2. Queued jobs behind a failed/cancelled dependency can never run (ids increase
        #    along --after chains, so one pass in id order cascades through a chain).
        with locked(cfg):
            jobs = load_jobs(cfg)
            for jid in sorted(jobs):
                job = jobs[jid]
                dep = dead_dependency(job, jobs) if job["state"] == QUEUED else None
                if dep is not None:
                    transition(job, CANCELLED, finished_at=now(),
                               reason=f"dependency {dep} {jobs[dep]['state']}")
                    save_job(cfg, job)
                    self.say(f"job {jid} {job['name']}: cancelled, dependency {dep} "
                             f"{jobs[dep]['state']}")
        # 3. Start what fits. The nvidia-smi snapshot is taken right before deciding; the
        #    supervisor checks the card once more right before it launches anything.
        try:
            gpus = query_smi(cfg)
        except SmiError as exc:
            self.say(f"{exc}; starting no GPU job this tick")
            gpus = []
        with locked(cfg):
            jobs = load_jobs(cfg)
            claimed = claimed_cards(jobs)
            idle = rank_cards(idle_cards(gpus, self.names, claimed, read_reserved(cfg),
                                         cfg.idle_mib))
            cap = read_max_cards(cfg)
            if cap is not None:
                idle = idle[:max(0, cap - len(claimed))]
            for job, cards in plan(jobs, idle):
                self.launch(job, cards)

    def launch(self, job: dict, cards: list) -> None:
        """Hand the job to a new detached supervisor. Called under the lock, so the
        supervisor reads the record only after its pid is saved in it."""
        transition(job, STARTING, launched_at=now(), phase="supervisor starting",
                   cards=[{"index": g.index, "uuid": g.uuid, "name": g.name} for g in cards])
        d = job_dir(self.cfg, job)
        with open(d / LOGS["supervisor"], "ab") as out:
            p = subprocess.Popen([sys.executable, str(THIS), "_supervise", str(job["id"])],
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 cwd=d, start_new_session=True)
        self.children.append(p)
        job["pids"] = {"supervisor": proc_record(p.pid)}
        save_job(self.cfg, job)
        self.adopted.add(job["id"])
        where = ", ".join(g.short() for g in cards) or "no GPU"
        self.say(f"job {job['id']} {job['name']}: started on {where} (supervisor {p.pid})")

    def run(self) -> int:
        cfg = self.cfg
        cfg.home.mkdir(parents=True, exist_ok=True)
        info_path = cfg.home / "daemon.json"
        lock = open(cfg.home / "daemon.lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"a gpuq daemon is already running: {read_daemon(cfg)}")
        other = read_daemon(cfg)
        if other and daemon_alive(other):         # belt and braces if flock is not shared
            raise SystemExit(f"a gpuq daemon is already running: {other}")
        info = {**proc_record(os.getpid()), "host": socket.gethostname(),
                "allow_names": list(self.names[len(DEFAULT_CARD_NAMES):]), "since": now()}
        write_json(info_path, info)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._on_signal)
        self.say(f"daemon started pid {os.getpid()}; cards: {', '.join(self.names)}; "
                 f"state in {cfg.home}")
        try:
            while not self.stopping:
                self.tick()
                deadline = now() + cfg.tick
                while not self.stopping and now() < deadline:
                    time.sleep(0.5)
        finally:
            if read_daemon(cfg).get("pid") == os.getpid():
                info_path.unlink()
            running = [j["id"] for j in load_jobs(cfg).values() if j["state"] in ACTIVE]
            self.say(f"daemon stopped; jobs still running under their own supervisors: "
                     f"{running or 'none'}")
            lock.close()
        return 0

    def _on_signal(self, signum, _frame) -> None:
        self.stopping = True


def read_daemon(cfg: Cfg) -> dict:
    try:
        return json.loads((cfg.home / "daemon.json").read_text())
    except (OSError, ValueError):
        return {}


def daemon_alive(info: dict) -> bool:
    return bool(info) and info.get("host") == socket.gethostname() and alive(info)


# ---------------------------------------------------------------------------- supervisor

class Supervisor:
    """Owns one started job until it is final. Runs detached (own session), so it outlives
    the daemon. SIGTERM (from `cancel`) makes it stop the command and the server cleanly."""

    def __init__(self, cfg: Cfg, jid: int):
        self.cfg, self.jid = cfg, jid
        self.stop = False
        self.recs = {}                   # "server"/"command" -> {pid, start}
        self.popens = {}

    def say(self, msg: str) -> None:
        print(log_line(f"job {self.jid}: {msg}"), flush=True)

    def _on_signal(self, signum, _frame) -> None:
        self.stop = True

    def update(self, fn=None, **fields) -> dict:
        def apply(job):
            if fn:
                fn(job)
            job.update(fields)
        return mutate(self.cfg, self.jid, apply)

    def run(self) -> int:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._on_signal)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            return self._run()
        except BaseException as exc:
            self.say("supervisor error:\n" + traceback.format_exc())
            self.stop_all()
            self.update(lambda j: j["state"] in ACTIVE and transition(
                j, FAILED, finished_at=now(), phase="", reason=f"supervisor error: {exc!r}"))
            return 1

    def stop_all(self) -> None:
        for key in ("command", "server"):
            if key in self.recs:
                stop_group(self.recs[key], self.cfg.term_wait, self.say, self.popens.get(key))

    def _run(self) -> int:
        cfg = self.cfg
        with locked(cfg):
            job = get_job(cfg, self.jid)
        if job["state"] != STARTING or job["pids"].get("supervisor", {}).get("pid") != os.getpid():
            self.say(f"not my job to run (state {job['state']}); exiting")
            return 1
        d = job_dir(cfg, job)
        cards = job["cards"]
        # 1. The daemon's snapshot is not a reservation: look at the card(s) once more.
        if cards:
            try:
                gpus = {g.uuid: g for g in query_smi(cfg)}
                busy = [c for c in cards if c["uuid"] not in gpus
                        or not gpus[c["uuid"]].free(cfg.idle_mib)]
            except SmiError as exc:
                busy, why = cards, str(exc)
            else:
                why = "card(s) " + ", ".join(str(c["index"]) for c in busy) + " no longer idle"
            if busy:
                self.say(f"backing off: {why}; back to the queue")
                self.update(lambda j: transition(
                    j, QUEUED, **{**fresh_runtime(), "reason": f"backed off at launch: {why}",
                                  "backoffs": j.get("backoffs", 0) + 1}))
                return 0
        if self.stop:
            return self.finish(None, cancelled=True, release="")
        env = job_env(cfg, job)
        # 2. vLLM, if asked: own port, own process group, wait for /health.
        if job["needs"] == "vllm":
            card = cards[0]

            def take_port(j):
                taken = {o["port"] for o in load_jobs(cfg).values()
                         if o["state"] in ACTIVE and o["id"] != j["id"] and o["port"]}
                j["port"] = pick_port(cfg.base_port, taken)
                j["phase"] = "vllm loading"
            port = self.update(take_port)["port"]
            argv = [t.format(repo=cfg.repo, index=card["index"], uuid=card["uuid"], port=port)
                    for t in shlex.split(cfg.vllm_cmd)]
            # Not VLLM_PORT: vLLM reads that name as the base of its internal ports, so two
            # servers started together collide on it.
            senv = {k: v for k, v in env.items() if k != "VLLM_PORT"}
            self.say(f"starting vLLM on card {card['index']} port {port}: {' '.join(argv)}")
            if not self.start("server", argv, d / LOGS["vllm"], cfg.repo, senv):
                return self.finish(None, release=self.await_release(cards),
                                   reason="could not start the vLLM server (see vllm.log)")
            problem = self.wait_health(port)
            if problem:
                self.stop_all()
                return self.finish(None, cancelled=self.stop, reason=problem,
                                   release=self.await_release(cards))
            models = d / "models.yaml"
            models.write_text(rewrite_models_yaml((cfg.repo / "configs/models.yaml").read_text(),
                                                  port))
            env.update(GPUQ_PORT=str(port), VLLM_BASE_URL=f"http://localhost:{port}/v1",
                       MODELS_YAML=str(models))
        # 3. The command.
        self.say(f"running in {job['cwd']}: {shlex.join(job['cmd'])}")
        with open(d / LOGS["stdout"], "ab") as out:
            out.write(f"### gpuq job {self.jid} attempt {job['attempt']} {time.strftime('%F %T')} "
                      f"cards={[c['index'] for c in cards]} port={job['port']}\n".encode())
        if not self.start("command", job["cmd"], d / LOGS["stdout"], job["cwd"], env):
            self.stop_all()
            return self.finish(None, release=self.await_release(cards),
                               reason="could not start the command (see supervisor.log)")
        self.update(lambda j: transition(j, RUNNING, started_at=now(), phase="running"))
        cmd = self.popens["command"]
        while cmd.poll() is None and not self.stop:
            time.sleep(cfg.poll)
        rc = cmd.poll()
        self.update(phase="stopping")
        # Always stop the whole group: also after a normal exit, stray children must go.
        self.stop_all()
        cancelled = rc is None
        if cancelled:
            rc = cmd.poll()
        return self.finish(rc, cancelled=cancelled, release=self.await_release(cards))

    def start(self, key: str, argv: list, logfile: Path, cwd, env: dict) -> bool:
        """Start argv in its own session; record its identity before anything else."""
        try:
            with open(logfile, "ab") as out:
                p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            self.say(f"cannot start {key}: {exc}")
            return False
        self.popens[key] = p
        self.recs[key] = proc_record(p.pid)
        if self.recs[key]["start"] is None:      # already gone: keep a record ps can never match
            self.recs[key]["start"] = "exited"

        def record(j):
            j["pids"][key] = self.recs[key]
        self.update(record)
        return True

    def wait_health(self, port: int):
        """None when /health answers 200; else why not. Fails fast if the server dies."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        server = self.popens["server"]
        deadline = now() + self.cfg.health_timeout
        while now() < deadline:
            if self.stop:
                return "cancelled while vLLM was loading"
            rc = server.poll()
            if rc is not None:
                return f"vLLM server exited with code {rc} while loading (see vllm.log)"
            try:
                with opener.open(f"http://localhost:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        self.say(f"vLLM healthy on port {port}")
                        return None
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(self.cfg.poll)
        return f"vLLM not healthy after {self.cfg.health_timeout:.0f} s"

    def await_release(self, cards: list) -> str:
        """After our processes are stopped, wait until the card(s) are idle again. If a
        process is still there, say whether it is one of ours (lingering) or another user's
        (the card was taken right after us); either way the card is busy for the scheduler."""
        if not cards:
            return ""
        uuids = {c["uuid"] for c in cards}
        holders = ""
        for attempt in range(max(1, self.cfg.release_tries)):
            try:
                gpus = [g for g in query_smi(self.cfg) if g.uuid in uuids]
                procs = ps_table()
            except (SmiError, RuntimeError) as exc:
                holders = str(exc)
            else:
                if all(g.free(self.cfg.idle_mib) for g in gpus):
                    return "released"
                apps = [(g, pid, mib) for g in gpus for pid, mib in g.apps]
                foreign = [(g, pid, mib) for g, pid, mib in apps if owner(pid, procs) !=
                           pwd.getpwuid(ME).pw_name]
                holders = "; ".join(
                    f"card {g.index}: pid {pid} ({owner(pid, procs)}, {mib} MiB)"
                    for g, pid, mib in apps) or "; ".join(
                    f"card {g.index}: {g.used_mib} MiB used, no process" for g in gpus)
                if apps and len(foreign) == len(apps):
                    self.say(f"card taken by another user right after us: {holders}")
                    return f"taken by others: {holders}"
            if attempt + 1 < self.cfg.release_tries:
                time.sleep(self.cfg.release_wait)
        self.say(f"WARNING card not released: {holders}")
        return f"NOT released: {holders}"

    def finish(self, rc, cancelled=False, release="", reason="") -> int:
        state = CANCELLED if cancelled else DONE if rc == 0 else FAILED
        if cancelled and not reason:
            reason = "cancelled by user"
        elif state == FAILED and not reason:
            reason = f"exit code {rc}"
        self.update(lambda j: transition(j, state, exit_code=rc, finished_at=now(), phase="",
                                         reason=reason, release=release))
        self.say(f"{state} (exit {rc}) {reason} {release}".rstrip())
        return 0


def job_env(cfg: Cfg, job: dict) -> dict:
    """The environment of a job: our venv first on PATH, HF cache on local disk, NCCL
    settings that work on this box, and the card(s) pinned by UUID (CUDA ordinals differ
    from nvidia-smi indices here). Jobs without a card see no GPU at all."""
    venv = cfg.workdir / "venv"
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", HF_HOME=str(cfg.workdir / "hf"), VIRTUAL_ENV=str(venv),
               PATH=f"{venv}/bin:{env.get('PATH', '/usr/bin:/bin')}",
               TOKENIZERS_PARALLELISM="false", NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=",".join(c["uuid"] for c in job["cards"]),
               GPUQ_JOB_ID=str(job["id"]), GPUQ_JOB_DIR=str(job_dir(cfg, job)))
    return env


# ---------------------------------------------------------------------------- models.yaml

LOCAL_URL = re.compile(r"(https?://(?:localhost|127\.0\.0\.1)):\d+")


def rewrite_models_yaml(text: str, port: int) -> str:
    """configs/models.yaml pointed at the job's own vLLM server: every localhost URL gets
    `port`, and in `serving:` each entry gets `port: <port>` and `gpus: [0]` (one replica,
    the job's card; the harness derives base_url from these). Line-based on purpose: the
    queue runs on the system python without PyYAML, and comments stay intact."""
    out, in_serving, skip_indent = [], False, None
    for line in text.splitlines(keepends=True):
        indent = len(line) - len(line.lstrip(" "))
        if skip_indent is not None:                # block-style list under an old `gpus:`
            if line.strip().startswith("-") and indent >= skip_indent:
                continue
            skip_indent = None
        if line[:1] not in ("", " ", "\t", "#", "\n", "\r"):
            in_serving = line.startswith("serving:")
        line = LOCAL_URL.sub(lambda m: f"{m.group(1)}:{port}", line)
        if in_serving:
            m = re.match(r"^(\s+)port\s*:", line)
            if m:
                line = f"{m.group(1)}port: {port}            # gpuq: this job's server\n"
            m = re.match(r"^(\s+)gpus\s*:", line)
            if m:
                line = f"{m.group(1)}gpus: [0]               # gpuq: the job's one card\n"
                skip_indent = len(m.group(1))
        out.append(line)
    return "".join(out)


def replace_top_key(text: str, key: str, value) -> str:
    """Set top-level `key:` of a YAML mapping to a scalar (JSON-quoted, valid YAML), dropping
    the old value and its indented/list block. Appended when the key is missing."""
    lines = text.splitlines(keepends=True)
    head = re.compile(rf"^{re.escape(key)}\s*:(\s|$)")

    def in_block(i):                   # is line i still part of the old value?
        if lines[i].strip():
            return lines[i][:1] in (" ", "\t", "-")
        while i < len(lines) and not lines[i].strip():     # blank: look past it
            i += 1
        return i < len(lines) and lines[i][:1] in (" ", "\t", "-")

    out, i, found = [], 0, False
    while i < len(lines):
        if head.match(lines[i]):
            found = True
            out.append(f"{key}: {json.dumps(value)}\n")
            i += 1
            while i < len(lines) and in_block(i):
                i += 1
            continue
        out.append(lines[i])
        i += 1
    if not found:
        if out and not out[-1].endswith("\n"):
            out.append("\n")
        out.append(f"{key}: {json.dumps(value)}\n")
    return "".join(out)


def with_models(argv: list) -> None:
    """exec a run script (run_economy.py / run_market.py / anything with --config) against
    the job's vLLM server: its config is copied into the job folder with `models:` set to
    $MODELS_YAML and `output_dir:` to <job>/results; for --resume RUN_DIR, RUN_DIR/config.yaml
    gets the new `models:` in place (original kept as config.yaml.pre_gpuq)."""
    models, jdir = os.environ.get("MODELS_YAML"), os.environ.get("GPUQ_JOB_DIR")
    if not (models and jdir):
        raise SystemExit("run_with_models.sh runs inside a gpuq `--needs vllm` job "
                         "(MODELS_YAML / GPUQ_JOB_DIR are not set)")
    if not argv:
        raise SystemExit("usage: run_with_models.sh <command> --config X ...")
    if "--launch-vllm" in argv:
        raise SystemExit("--launch-vllm would start a second server; the job already has one")
    argv = list(argv)

    def option(name):                  # (index, value) of `--name V` or `--name=V`
        for i, a in enumerate(argv):
            if a == name and i + 1 < len(argv):
                return i, argv[i + 1]
            if a.startswith(name + "="):
                return i, a.split("=", 1)[1]
        return None, None

    ri, run_dir = option("--resume")
    ci, config = option("--config")
    if run_dir:
        path = Path(run_dir) / "config.yaml"
        backup = path.with_name("config.yaml.pre_gpuq")
        if not backup.exists():
            backup.write_text(path.read_text())
        path.write_text(replace_top_key(path.read_text(), "models", models))
        print(f"gpuq: {path} now uses {models}", flush=True)
    elif config:
        text = replace_top_key(Path(config).read_text(), "models", models)
        text = replace_top_key(text, "output_dir", str(Path(jdir) / "results"))
        new = Path(jdir) / "run_config.yaml"
        new.write_text(text)
        if argv[ci] == "--config":
            argv[ci + 1] = str(new)
        else:
            argv[ci] = f"--config={new}"
        print(f"gpuq: running {config} as {new} (models: {models})", flush=True)
    else:
        raise SystemExit("give --config <run config> (or --resume RUN_DIR) explicitly")
    os.execvp(argv[0], argv)


# ---------------------------------------------------------------------------- CLI

def fmt_dur(seconds) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def last_line(path: Path, width: int = 60) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, fh.seek(0, 2) - 4096))
            lines = [ln.strip() for ln in fh.read().decode(errors="replace").splitlines()]
    except OSError:
        return ""
    lines = [ln for ln in lines if ln]
    return (lines[-1][:width] if lines else "")


def cards_text(job: dict) -> str:
    return ",".join(str(c["index"]) for c in job["cards"]) or "-"


def status(cfg: Cfg, recent: int = 10) -> None:
    jobs = load_jobs(cfg)
    info = read_daemon(cfg)
    if daemon_alive(info):
        extra = f", allow-name {info['allow_names']}" if info.get("allow_names") else ""
        print(f"daemon: running pid {info['pid']} for {fmt_dur(now() - info['since'])}{extra}")
    else:
        print("daemon: NOT running")
    names = DEFAULT_CARD_NAMES + tuple(info.get("allow_names", []) if daemon_alive(info) else ())
    try:
        reserved = read_reserved(cfg)
        idle = idle_cards(query_smi(cfg), names, claimed_cards(jobs), reserved, cfg.idle_mib)
        print("idle cards: " + (" ".join(g.short() for g in idle) or "none")
              + (f"   reserved: {' '.join(sorted(reserved))}" if reserved else "")
              + (f"   max cards: {read_max_cards(cfg)}" if read_max_cards(cfg) is not None else ""))
    except SmiError as exc:
        print(f"idle cards: unknown ({exc})")
    queued = sorted((j for j in jobs.values() if j["state"] == QUEUED),
                    key=lambda j: (j["seq"], j["id"]))
    print(f"\nQUEUED ({len(queued)})")
    if queued:
        print(f"  {'id':>4} {'name':<20} {'needs':<5} {'gpus':>4} {'after':<10} note")
        for j in queued:
            waits = [d for d in j["after"] if jobs.get(d, {}).get("state") != DONE]
            note = f"waiting for {waits}" if waits else j["reason"] or (
                "starts at the next daemon tick" if j["needs"] == "none" else "waiting for a card")
            print(f"  {j['id']:>4} {j['name'][:20]:<20} {j['needs']:<5} {j['gpus']:>4} "
                  f"{','.join(map(str, j['after'])) or '-':<10} {note}")
    active = sorted((j for j in jobs.values() if j["state"] in ACTIVE), key=lambda j: j["id"])
    print(f"\nRUNNING ({len(active)})")
    if active:
        print(f"  {'id':>4} {'name':<20} {'state':<8} {'card':<5} {'port':<5} {'elapsed':>8}  "
              f"phase / last log line")
        for j in active:
            line = j["phase"] if j["phase"] != "running" else last_line(
                job_dir(cfg, j) / LOGS["stdout"])
            print(f"  {j['id']:>4} {j['name'][:20]:<20} {j['state']:<8} {cards_text(j):<5} "
                  f"{j['port'] or '-':<5} {fmt_dur(now() - j['launched_at']):>8}  {line}")
    done = sorted((j for j in jobs.values() if j["state"] in FINAL),
                  key=lambda j: j["finished_at"] or 0)[-recent:]
    print(f"\nRECENT ({len(done)} of {sum(j['state'] in FINAL for j in jobs.values())})")
    if done:
        print(f"  {'id':>4} {'name':<20} {'state':<9} {'exit':>4} {'card':<5} {'took':>8}  "
              f"finished / note")
        for j in done:
            took = (j["finished_at"] - j["started_at"]) if j["started_at"] and j["finished_at"] \
                else None
            when = time.strftime("%m-%d %H:%M", time.localtime(j["finished_at"] or 0))
            note = " ".join(x for x in (j["reason"], j["release"]) if x)
            exit_code = "-" if j["exit_code"] is None else j["exit_code"]
            print(f"  {j['id']:>4} {j['name'][:20]:<20} {j['state']:<9} {exit_code:>4} "
                  f"{cards_text(j):<5} {fmt_dur(took):>8}  {when} {note}")


def cancel(cfg: Cfg, jid: int, wait: float = 180.0) -> None:
    """Queued: cancelled at once. Started: SIGTERM to its supervisor (ours, verified), which
    stops the command and the server; if the supervisor is gone, clean up here."""
    with locked(cfg):
        job = get_job(cfg, jid)
        if job["state"] in FINAL:
            print(f"job {jid} is already {job['state']}")
            return
        if job["state"] == QUEUED:
            transition(job, CANCELLED, finished_at=now(), reason="cancelled by user")
            save_job(cfg, job)
            print(f"job {jid} cancelled (was queued)")
            return
        job["cancel_requested"] = True
        save_job(cfg, job)
    sup = job["pids"].get("supervisor")
    if alive(sup):
        os.kill(sup["pid"], signal.SIGTERM)
        print(f"job {jid}: asked its supervisor (pid {sup['pid']}) to stop it ...", flush=True)
        deadline = now() + wait
        while now() < deadline and get_job(cfg, jid)["state"] in ACTIVE:
            time.sleep(1)
    else:
        reap_dead(cfg, job, lambda m: print(f"job {jid}: {m}"))
    job = get_job(cfg, jid)
    print(f"job {jid}: {job['state']} {job['reason']} {job['release']}".rstrip())


def retry(cfg: Cfg, jid: int) -> None:
    """Re-queue a finished job at the end of the queue; old logs are kept as *.attemptN.*"""
    def again(job):
        if job["state"] not in FINAL:
            raise SystemExit(f"job {jid} is {job['state']}; only finished jobs can be retried")
        d, n = job_dir(cfg, job), job["attempt"]
        for name in (*LOGS.values(), "models.yaml", "run_config.yaml"):
            if (d / name).exists():
                stem, dot, ext = name.rpartition(".")
                os.replace(d / name, d / f"{stem}.attempt{n}.{ext}")
        transition(job, QUEUED, **fresh_runtime(), attempt=n + 1, seq=now())
    mutate(cfg, jid, again)
    print(f"job {jid} queued again")


def stop_daemon(cfg: Cfg) -> None:
    info = read_daemon(cfg)
    if not daemon_alive(info):
        print("no daemon running")
        return
    os.kill(info["pid"], signal.SIGTERM)
    deadline = now() + 30
    while now() < deadline and alive(info):
        time.sleep(0.5)
    print("daemon stopped" if not alive(info) else f"daemon pid {info['pid']} still running")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = []
    if "--" in argv:
        cut = argv.index("--")
        argv, cmd = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit", help="queue a job: submit [options] -- command ...")
    s.add_argument("--name", required=True)
    s.add_argument("--needs", choices=("vllm", "gpu", "none"), default="gpu")
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--min-mem-gb", type=float, default=20)
    s.add_argument("--after", type=int, nargs="+", action="extend", default=[])
    s.add_argument("--cwd", help="working directory (default: the repo)")
    d = sub.add_parser("daemon", help="run the scheduler loop (in tmux)")
    d.add_argument("--allow-name", action="append", default=[],
                   help="also use cards whose name contains this (testing only)")
    sub.add_parser("stop-daemon")
    sub.add_parser("status")
    ls = sub.add_parser("list", help="id, state, folder per job (tab separated)")
    ls.add_argument("--state", help="comma separated states to keep")
    lg = sub.add_parser("logs")
    lg.add_argument("id", type=int)
    lg.add_argument("-n", type=int, default=50)
    which = lg.add_mutually_exclusive_group()
    which.add_argument("--vllm", action="store_true")
    which.add_argument("--supervisor", action="store_true")
    c = sub.add_parser("cancel")
    c.add_argument("ids", type=int, nargs="+")
    r = sub.add_parser("retry")
    r.add_argument("ids", type=int, nargs="+")
    sub.add_parser("with-models", help="(run_with_models.sh) run -- <script> --config X ...")
    sv = sub.add_parser("_supervise", help=argparse.SUPPRESS)
    sv.add_argument("id", type=int)
    args = ap.parse_args(argv)
    if cmd and args.action not in ("submit", "with-models"):
        ap.error("`--` is only for submit and with-models")
    cfg = Cfg.from_env()

    if args.action == "submit":
        job = submit(cfg, args.name, cmd, args.needs, args.gpus, args.min_mem_gb, args.after,
                     args.cwd)
        print(job["id"])
    elif args.action == "daemon":
        return Daemon(cfg, args.allow_name).run()
    elif args.action == "stop-daemon":
        stop_daemon(cfg)
    elif args.action == "status":
        status(cfg)
    elif args.action == "list":
        keep = set(args.state.split(",")) if args.state else None
        for jid, job in sorted(load_jobs(cfg).items()):
            if keep is None or job["state"] in keep:
                print(f"{jid}\t{job['state']}\t{job['dir']}")
    elif args.action == "logs":
        job = get_job(cfg, args.id)
        name = LOGS["vllm" if args.vllm else "supervisor" if args.supervisor else "stdout"]
        path = job_dir(cfg, job) / name
        if not path.exists():
            raise SystemExit(f"{path}: not written yet")
        with open(path, "rb") as fh:
            sys.stdout.write("".join(fh.read().decode(errors="replace").splitlines(True)[-args.n:]))
    elif args.action == "cancel":
        for jid in args.ids:
            cancel(cfg, jid)
    elif args.action == "retry":
        for jid in args.ids:
            retry(cfg, jid)
    elif args.action == "with-models":
        with_models(cmd)
    elif args.action == "_supervise":
        return Supervisor(cfg, args.id).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
