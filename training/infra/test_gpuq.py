"""Tests for gpuq.py. Plain stdlib: `python3 -m unittest test_gpuq` from this folder (or
`python3 -m unittest discover -s training/infra -p 'test_gpuq.py'` from the repo root).

No GPU is used: nvidia-smi is replaced by a script printing canned CSV, and the vLLM server
by a small HTTP server that also starts a child process, so the tests can check that
stopping a job leaves no process of its groups behind."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpuq  # noqa: E402

# nvidia-smi output captured on the box (GPU 1 and the 2080 Ti #3 idle).
GPUS_CSV = """\
0, GPU-e594e70b, NVIDIA GeForce RTX 3090, 21640, 24576
1, GPU-c13e7b1a, NVIDIA GeForce RTX 3090, 1, 24576
2, GPU-8394b5a5, NVIDIA GeForce RTX 2080 Ti, 1099, 11264
3, GPU-5d23e957, NVIDIA GeForce RTX 2080 Ti, 1, 11264
4, GPU-67954fec, NVIDIA GeForce RTX 4090, 19929, 24564
5, GPU-c4c09315, NVIDIA RTX A5000, 4905, 24564
6, GPU-dee40236, NVIDIA RTX A5000, 4865, 24564
7, GPU-509a713d, NVIDIA RTX A5000, 4865, 24564
"""
APPS_CSV = """\
GPU-e594e70b, 2668459, 21632
GPU-8394b5a5, 3171225, 1096
GPU-67954fec, 46327, 19922
GPU-c4c09315, 3140331, 2468
GPU-c4c09315, 3141358, 2428
GPU-dee40236, 3178830, 2428
GPU-509a713d, 3177301, 2428
"""
NAMES = gpuq.DEFAULT_CARD_NAMES


def idle_indices(gpus_csv, apps_csv, names=NAMES, claimed=(), reserved=()):
    gpus = gpuq.parse_smi(gpus_csv, apps_csv)
    return [g.index for g in gpuq.idle_cards(gpus, names, set(claimed), set(reserved), 300)]


class IdleCards(unittest.TestCase):
    def test_only_idle_24gb_card(self):
        self.assertEqual(idle_indices(GPUS_CSV, APPS_CSV), [1])

    def test_2080ti_only_with_allow_name(self):
        self.assertEqual(idle_indices(GPUS_CSV, APPS_CSV, NAMES + ("2080 Ti",)), [1, 3])

    def test_foreign_process_appears(self):
        apps = APPS_CSV + "GPU-c13e7b1a, 999999, 150\n"   # tiny, but a compute process
        self.assertEqual(idle_indices(GPUS_CSV, apps), [])

    def test_memory_without_process_is_busy(self):
        gpus = GPUS_CSV.replace("RTX 3090, 1, 24576", "RTX 3090, 400, 24576")
        self.assertEqual(idle_indices(gpus, APPS_CSV), [])

    def test_unknown_memory_is_busy(self):
        gpus = GPUS_CSV.replace("RTX 3090, 1, 24576", "RTX 3090, [N/A], 24576")
        self.assertEqual(idle_indices(gpus, APPS_CSV), [])

    def test_claimed_and_reserved(self):
        self.assertEqual(idle_indices(GPUS_CSV, APPS_CSV, claimed={"GPU-c13e7b1a"}), [])
        self.assertEqual(idle_indices(GPUS_CSV, APPS_CSV, reserved={"1"}), [])
        self.assertEqual(idle_indices(GPUS_CSV, APPS_CSV, reserved={"GPU-c13e7b1a"}), [])

    def test_empty_or_garbage_output(self):
        self.assertEqual(gpuq.parse_smi("", ""), [])
        self.assertEqual(idle_indices("No devices were found\n", ""), [])


def mkjob(jid, needs="gpu", gpus=1, after=(), state="queued", mem=20, seq=None):
    return {"id": jid, "needs": needs, "gpus": gpus if needs != "none" else 0, "after": list(after),
            "state": state, "min_mem_gb": mem, "seq": seq if seq is not None else jid,
            "history": [], "cards": []}


def card(i, total=24576):
    return gpuq.Gpu(i, f"GPU-{i}", "NVIDIA GeForce RTX 3090", 1, total)


class Planning(unittest.TestCase):
    def ids(self, jobs, idle):
        return [(j["id"], [g.index for g in cards]) for j, cards in
                gpuq.plan({j["id"]: j for j in jobs}, idle)]

    def test_fifo(self):
        jobs = [mkjob(3, seq=1), mkjob(1, seq=2), mkjob(2, seq=3)]
        self.assertEqual(self.ids(jobs, [card(5), card(6)]), [(3, [5]), (1, [6])])

    def test_after_waits_for_done(self):
        jobs = [mkjob(1, state="running"), mkjob(2, after=[1]), mkjob(3)]
        self.assertEqual(self.ids(jobs, [card(0), card(1)]), [(3, [0])])
        jobs[0]["state"] = "done"
        self.assertEqual(self.ids(jobs, [card(0), card(1)]), [(2, [0]), (3, [1])])
        jobs[0]["state"] = "failed"
        self.assertEqual(self.ids(jobs, [card(0)]), [(3, [0])])

    def test_head_of_line_gpu_job_blocks_later_gpu_jobs_only(self):
        jobs = [mkjob(1, gpus=2), mkjob(2), mkjob(3, needs="none")]
        self.assertEqual(self.ids(jobs, [card(0)]), [(3, [])])

    def test_min_mem(self):
        jobs = [mkjob(1, mem=20)]
        self.assertEqual(self.ids(jobs, [card(3, total=11264)]), [])
        jobs = [mkjob(1, mem=10)]
        self.assertEqual(self.ids(jobs, [card(3, total=11264)]), [(1, [3])])

    def test_dead_dependency(self):
        jobs = {1: mkjob(1, state="cancelled"), 2: mkjob(2, after=[1]), 3: mkjob(3, after=[2])}
        self.assertEqual(gpuq.dead_dependency(jobs[2], jobs), 1)
        self.assertIsNone(gpuq.dead_dependency(jobs[3], jobs))


class Transitions(unittest.TestCase):
    def test_legal_path_and_history(self):
        job = mkjob(1)
        for s in ("starting", "running", "done", "queued", "starting", "queued", "cancelled"):
            gpuq.transition(job, s)
        self.assertEqual([h[0] for h in job["history"]],
                         ["starting", "running", "done", "queued", "starting", "queued", "cancelled"])

    def test_illegal(self):
        for frm, to in (("queued", "running"), ("queued", "done"), ("running", "queued"),
                        ("running", "starting"), ("done", "running"), ("failed", "done")):
            with self.assertRaises(ValueError):
                gpuq.transition(mkjob(1, state=frm), to)


class Ports(unittest.TestCase):
    def test_skips_taken_and_listening(self):
        busy = {8742}
        port = gpuq.pick_port(8741, taken={8741}, in_use=lambda p: p in busy)
        self.assertEqual(port, 8743)

    def test_real_listener(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            p = s.getsockname()[1]
            self.assertTrue(gpuq.port_in_use(p))
            self.assertNotEqual(gpuq.pick_port(p, taken=set()), p)


class ModelsYaml(unittest.TestCase):
    REPO_MODELS = HERE.parents[1] / "configs" / "models.yaml"

    def test_repo_file(self):
        out = gpuq.rewrite_models_yaml(self.REPO_MODELS.read_text(), 8745)
        self.assertNotIn("localhost:8000", out)
        self.assertEqual(out.count("base_url: http://localhost:8745/v1"), 2)
        self.assertIn("    port: 8745", out)
        self.assertIn("    gpus: [0]", out)
        try:
            import yaml
        except ImportError:
            return
        data = yaml.safe_load(out)
        self.assertEqual(data["serving"]["base"]["port"], 8745)
        self.assertEqual(data["serving"]["base"]["gpus"], [0])
        self.assertEqual(data["models"]["ta"]["base_url"], "http://localhost:8745/v1")
        self.assertEqual(data["serving"]["base"]["extra_args"][0], "--language-model-only")

    def test_block_list_and_hosted_urls(self):
        text = ("models:\n  a: {base_url: 'http://127.0.0.1:9000/v1'}\n"
                "  b: {base_url: https://api.example.com/v1}\n"
                "serving:\n  a:\n    gpus:\n      - 0\n      - 1\n    port: 9000\n"
                "    max_loras: 8\n")
        out = gpuq.rewrite_models_yaml(text, 8750)
        self.assertIn("http://127.0.0.1:8750/v1", out)
        self.assertIn("https://api.example.com/v1", out)
        self.assertNotIn("- 1", out)
        self.assertIn("    max_loras: 8", out)

    def test_replace_top_key(self):
        text = "name: x\nmodels:\n  - a.yaml\n\n  - b.yaml\nseed: 0\n"
        self.assertEqual(gpuq.replace_top_key(text, "models", "/j/m.yaml"),
                         'name: x\nmodels: "/j/m.yaml"\nseed: 0\n')
        self.assertEqual(gpuq.replace_top_key("models: configs/models.yaml # c\n\nseed: 0", "models", "m"),
                         'models: "m"\n\nseed: 0')
        self.assertEqual(gpuq.replace_top_key("seed: 0", "output_dir", "/r"),
                         'seed: 0\noutput_dir: "/r"\n')

    def test_with_models_rewrites_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "cfg.yaml").write_text("name: e\nmodels: configs/models.yaml\nseed: 1\n")
            env = {**os.environ, "MODELS_YAML": str(tmp / "models.yaml"), "GPUQ_JOB_DIR": str(tmp)}
            r = subprocess.run([sys.executable, str(HERE / "gpuq.py"), "with-models", "--",
                                sys.executable, "-c", "import sys; print(sys.argv[1:])",
                                "--phase", "1", "--config", "cfg.yaml"],
                               cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"['--phase', '1', '--config', '{tmp / 'run_config.yaml'}']", r.stdout)
            text = (tmp / "run_config.yaml").read_text()
            self.assertIn(f'models: "{tmp / "models.yaml"}"', text)
            self.assertIn(f'output_dir: "{tmp / "results"}"', text)
            r = subprocess.run([sys.executable, str(HERE / "gpuq.py"), "with-models", "--",
                                "x", "--config", "cfg.yaml", "--launch-vllm"],
                               cwd=tmp, env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)


FAKE_SMI = """#!/bin/sh
case "$*" in
  *query-gpu*) cat "{d}/gpus.csv" ;;
  *) cat "{d}/apps.csv" ;;
esac
"""
# Stand-in for vLLM: /health after an optional delay; starts a child so that the tests can
# check the whole process group is stopped; optionally ignores SIGTERM (forces SIGKILL).
FAKE_SERVER = """
import http.server, os, signal, subprocess, sys, time
port, delay, mode = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
if mode == "ignore-term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == "die":
    sys.exit(7)
child = subprocess.Popen(["sleep", "300"])
open(os.path.join(os.environ["GPUQ_JOB_DIR"], "child.pid"), "w").write(str(child.pid))
time.sleep(delay)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""
FAKE_CARD = "0, GPU-fake0, NVIDIA GeForce RTX 3090, 1, 24576\n"


class Live(unittest.TestCase):
    """Real daemon ticks, real detached supervisors, fake nvidia-smi and fake vLLM."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gpuq_test_"))
        (self.tmp / "gpus.csv").write_text(FAKE_CARD)
        (self.tmp / "apps.csv").write_text("")
        (self.tmp / "busy_apps.csv").write_text("GPU-fake0, 4242, 500\n")
        (self.tmp / "smi.sh").write_text(FAKE_SMI.format(d=self.tmp))
        (self.tmp / "server.py").write_text(FAKE_SERVER)
        repo = self.tmp / "repo"
        (repo / "configs").mkdir(parents=True)
        (repo / "configs" / "models.yaml").write_text(ModelsYaml.REPO_MODELS.read_text())
        self.env = mock.patch.dict(os.environ, {
            "GPUQ_HOME": str(self.tmp / "runs"), "GPUQ_REPO": str(repo),
            "GPUQ_WORKDIR": str(self.tmp / "work"), "GPUQ_SMI": f"sh {self.tmp}/smi.sh",
            "GPUQ_VLLM_CMD": f"{sys.executable} {self.tmp}/server.py {{port}} 0.5 normal",
            "GPUQ_BASE_PORT": "18741", "GPUQ_POLL": "0.2", "GPUQ_TERM_WAIT": "3",
            "GPUQ_RELEASE_TRIES": "2", "GPUQ_RELEASE_WAIT": "0.2", "GPUQ_HEALTH_TIMEOUT": "20"})
        self.env.start()
        self.cfg = gpuq.Cfg.from_env()
        self.log = []
        self.daemon = gpuq.Daemon(self.cfg, say=self.log.append)

    def tearDown(self):
        # Leave nothing behind even if a test failed half way: stop every group we recorded.
        for job in gpuq.load_jobs(self.cfg).values():
            for rec in job["pids"].values():
                gpuq.stop_group(rec, 1, lambda m: None)
        for child in self.daemon.children:
            child.wait(timeout=30)
        self.env.stop()

    def job(self, jid):
        return gpuq.get_job(self.cfg, jid)

    def drive(self, until, timeout=40):
        end = time.time() + timeout
        while time.time() < end:
            self.daemon.tick()
            if until():
                return
            time.sleep(0.2)
        self.fail(f"timeout; jobs: {json.dumps(gpuq.load_jobs(self.cfg), indent=1)}\n"
                  f"log: {self.log}")

    def final(self, *ids):
        return lambda: all(self.job(i)["state"] in gpuq.FINAL for i in ids)

    def assert_no_leftovers(self, jid):
        job = self.job(jid)
        procs = gpuq.ps_table()
        for key, rec in job["pids"].items():
            self.assertEqual(gpuq.group_members(rec, procs), [], f"{key} group still alive")
        child = gpuq.job_dir(self.cfg, job) / "child.pid"
        if child.exists():
            pid = int(child.read_text())
            self.assertNotIn(pid, procs, "the fake server's child survived")

    def test_none_chain_with_failure(self):
        a = gpuq.submit(self.cfg, "a", ["sh", "-c", "echo hi; echo CVD=[$CUDA_VISIBLE_DEVICES]"],
                        "none")["id"]
        b = gpuq.submit(self.cfg, "b", ["sh", "-c", "exit 3"], "none", after=[a])["id"]
        c = gpuq.submit(self.cfg, "c", ["true"], "none", after=[b])["id"]
        d = gpuq.submit(self.cfg, "d", ["true"], "none", after=[c])["id"]
        self.drive(self.final(a, b, c, d))
        self.assertEqual([self.job(i)["state"] for i in (a, b, c, d)],
                         ["done", "failed", "cancelled", "cancelled"])
        self.assertEqual(self.job(b)["exit_code"], 3)
        self.assertIn("dependency 2 failed", self.job(c)["reason"])
        out = (gpuq.job_dir(self.cfg, self.job(a)) / "stdout.log").read_text()
        self.assertIn("CVD=[]", out)                  # no-GPU jobs see no card
        # retry: back to the queue, old log kept
        gpuq.retry(self.cfg, b)
        self.assertEqual(self.job(b)["state"], "queued")
        self.assertTrue((gpuq.job_dir(self.cfg, self.job(b)) / "stdout.attempt1.log").exists())

    def test_cancel_running_none_job(self):
        jid = gpuq.submit(self.cfg, "long", ["sh", "-c", "sleep 60 & sleep 60"], "none")["id"]
        self.drive(lambda: self.job(jid)["state"] == "running")
        gpuq.cancel(self.cfg, jid)
        self.assertEqual(self.job(jid)["state"], "cancelled")
        self.assert_no_leftovers(jid)

    def test_cancel_queued(self):
        jid = gpuq.submit(self.cfg, "q", ["true"], "gpu", gpus=2)["id"]   # one card: never fits
        self.daemon.tick()
        self.assertEqual(self.job(jid)["state"], "queued")
        gpuq.cancel(self.cfg, jid)
        self.assertEqual(self.job(jid)["state"], "cancelled")

    def test_gpu_job_pins_card_by_uuid(self):
        jid = gpuq.submit(self.cfg, "g", ["sh", "-c", "echo CVD=$CUDA_VISIBLE_DEVICES "
                                          "ORDER=$CUDA_DEVICE_ORDER NCCL=$NCCL_P2P_DISABLE"])["id"]
        self.drive(self.final(jid))
        self.assertEqual(self.job(jid)["state"], "done")
        self.assertEqual(self.job(jid)["release"], "released")
        out = (gpuq.job_dir(self.cfg, self.job(jid)) / "stdout.log").read_text()
        self.assertIn("CVD=GPU-fake0 ORDER=PCI_BUS_ID NCCL=1", out)

    def test_card_busy_is_not_used(self):
        (self.tmp / "apps.csv").write_text("GPU-fake0, 4242, 150\n")
        jid = gpuq.submit(self.cfg, "g", ["true"])["id"]
        for _ in range(3):
            self.daemon.tick()
        self.assertEqual(self.job(jid)["state"], "queued")

    def test_backs_off_when_card_taken_before_launch(self):
        # The daemon's snapshot says idle; by the time the supervisor looks, someone is there.
        (self.tmp / "smi_busy.sh").write_text(FAKE_SMI.format(d=self.tmp).replace(
            "apps.csv", "busy_apps.csv"))
        os.environ["GPUQ_SMI"] = f"sh {self.tmp}/smi_busy.sh"     # what supervisors see
        jid = gpuq.submit(self.cfg, "g", ["true"])["id"]
        self.daemon.tick()
        end = time.time() + 20
        while self.job(jid)["state"] == "starting" and time.time() < end:
            time.sleep(0.2)
        job = self.job(jid)
        self.assertEqual(job["state"], "queued")
        self.assertIn("backed off", job["reason"])
        self.assertIsNone(job["started_at"])

    def test_vllm_job_normal_completion(self):
        check = ("import os, urllib.request; "
                 "print('health', urllib.request.urlopen(os.environ['VLLM_BASE_URL'][:-3] + "
                 "'/health').status); print('models', os.path.exists(os.environ['MODELS_YAML']))")
        jid = gpuq.submit(self.cfg, "v", [sys.executable, "-c", check], "vllm")["id"]
        self.drive(self.final(jid))
        job = self.job(jid)
        self.assertEqual(job["state"], "done", job)
        self.assertGreaterEqual(job["port"], 18741)
        out = (gpuq.job_dir(self.cfg, job) / "stdout.log").read_text()
        self.assertIn("health 200", out)
        self.assertIn("models True", out)
        models = (gpuq.job_dir(self.cfg, job) / "models.yaml").read_text()
        self.assertIn(f"localhost:{job['port']}/v1", models)
        self.assert_no_leftovers(jid)

    def test_vllm_job_cancel_with_stubborn_server(self):
        os.environ["GPUQ_VLLM_CMD"] = f"{sys.executable} {self.tmp}/server.py {{port}} 0 ignore-term"
        jid = gpuq.submit(self.cfg, "v", ["sleep", "60"], "vllm")["id"]
        self.drive(lambda: self.job(jid)["state"] == "running")
        gpuq.cancel(self.cfg, jid)
        self.assertEqual(self.job(jid)["state"], "cancelled")
        self.assert_no_leftovers(jid)

    def test_vllm_server_dies_while_loading(self):
        os.environ["GPUQ_VLLM_CMD"] = f"{sys.executable} {self.tmp}/server.py {{port}} 0 die"
        jid = gpuq.submit(self.cfg, "v", ["true"], "vllm")["id"]
        self.drive(self.final(jid))
        job = self.job(jid)
        self.assertEqual(job["state"], "failed")
        self.assertIn("exited with code 7", job["reason"])
        self.assertIsNone(job["started_at"])           # the command never ran

    def test_readopt_and_reap_after_daemon_restart(self):
        # Two jobs "started by an earlier daemon": one supervisor alive, one dead but with
        # its server group still running.
        live = gpuq.submit(self.cfg, "live", ["true"], "none")["id"]
        dead = gpuq.submit(self.cfg, "dead", ["true"], "none")["id"]
        sup = subprocess.Popen(["sleep", "30"], start_new_session=True)
        gone = subprocess.Popen(["sleep", "30"], start_new_session=True)
        server = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30"], start_new_session=True)
        recs = {live: {"supervisor": gpuq.proc_record(sup.pid)},
                dead: {"supervisor": gpuq.proc_record(gone.pid),
                       "server": gpuq.proc_record(server.pid)}}
        gone.kill()
        gone.wait()
        for jid in (live, dead):
            def started(j, jid=jid):
                gpuq.transition(j, "starting", launched_at=time.time(), pids=recs[jid])
                gpuq.transition(j, "running", started_at=time.time())
            gpuq.mutate(self.cfg, jid, started)
        try:
            gpuq.Daemon(self.cfg, say=self.log.append).tick()       # a fresh daemon
            self.assertEqual(self.job(live)["state"], "running")
            self.assertTrue(any("adopted" in m for m in self.log))
            self.assertEqual(self.job(dead)["state"], "failed")
            self.assertIn("supervisor died", self.job(dead)["reason"])
            server.wait(timeout=10)
            self.assert_no_leftovers(dead)
            # never re-launched: still failed after more ticks
            self.daemon.tick()
            self.assertEqual(self.job(dead)["state"], "failed")
        finally:
            sup.kill()
            sup.wait()

    def test_foreign_pid_never_signalled(self):
        # A record whose pid now belongs to another process (different start time) is not ours.
        other = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            rec = {"pid": other.pid, "start": "Thu Jan  1 00:00:00 1970"}
            self.assertFalse(gpuq.alive(rec))
            self.assertEqual(gpuq.group_members(rec), [])
            self.assertTrue(gpuq.stop_group(rec, 1, self.log.append))
            self.assertIsNone(other.poll())             # untouched
        finally:
            other.kill()
            other.wait()

    def test_single_daemon(self):
        first = subprocess.Popen([sys.executable, str(HERE / "gpuq.py"), "daemon"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        try:
            end = time.time() + 10
            while not gpuq.daemon_alive(gpuq.read_daemon(self.cfg)) and time.time() < end:
                time.sleep(0.1)
            second = subprocess.run([sys.executable, str(HERE / "gpuq.py"), "daemon"],
                                    capture_output=True, text=True, timeout=20)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("already running", second.stderr)
            r = subprocess.run([sys.executable, str(HERE / "gpuq.py"), "stop-daemon"],
                               capture_output=True, text=True, timeout=40)
            self.assertIn("daemon stopped", r.stdout)
            self.assertEqual(first.wait(timeout=10), 0)
            self.assertEqual(gpuq.read_daemon(self.cfg), {})
        finally:
            if first.poll() is None:
                first.send_signal(signal.SIGTERM)
                first.wait()


if __name__ == "__main__":
    unittest.main()
