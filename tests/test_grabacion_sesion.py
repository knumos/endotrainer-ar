"""Grabacion de sesion (feat/grabacion-sesion): OFF por defecto, REC en HUD, permisos 0600/0700, creacion exclusiva,
retencion, JSONL sin datos personales, negativa en modo con login y replay de un AVI sintetico."""
import getpass, json, os, socket, stat, tempfile, threading, time, unittest
from unittest import mock
import numpy as np
import cv2

from endotrainer.core import recorder as R
from endotrainer.core.recorder import SessionRecorder, prune, frame_record, recorder_cfg, set_secure_mode, secure_mode_active
from endotrainer.core.storage import private_open

POSIX = os.name == "posix"
GREEN = (60, 170, 60)


def jaw_frame(gap, w=640, h=360):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    if gap is not None:
        for cx in ((w / 2 - gap / 2, w / 2 + gap / 2) if gap > 0 else (w / 2,)):
            img[170:200, int(cx) - 5:int(cx) + 5 + (6 if gap == 0 else 0)] = GREEN
    return img


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.base = os.path.join(self.tmp.name, "sessions")
        self.env = mock.patch.dict(os.environ, {R.SECURE_ENV: ""}); self.env.start(); set_secure_mode(False)

    def tearDown(self):
        set_secure_mode(False); self.env.stop(); self.tmp.cleanup()

    def record(self, n=10, overlay=False, **cfg):
        rec = SessionRecorder({"record_video": True, "record_overlay": overlay, **cfg}, self.base, verbose=False)
        self.assertTrue(rec.start(15))
        for i in range(n):
            idx = rec.submit_raw(jaw_frame(40), time.perf_counter())
            rec.log_frame(frame_record(idx, 0.1 * i, aruco=4, stages={"color_hsv": 1.2}, events=[{"t": 0.1 * i, "tipo": "vaso_ligado", "estructura": "ileocolica"}]))
            rec.submit_overlay(np.zeros((720, 1280, 3), np.uint8), now=float(i))
        rec.stop()
        return rec


class Defaults(Base):
    def test_off_by_default(self):
        c = recorder_cfg(None)
        self.assertFalse(c["record_video"]); self.assertFalse(c["record_overlay"])
        self.assertEqual((c["overlay_width"], c["max_total_gb"], c["max_age_days"]), (640, 5.0, 14.0))
        rec = SessionRecorder({}, self.base, verbose=False)
        self.assertFalse(rec.start(30)); self.assertFalse(rec.active)
        self.assertIsNone(rec.submit_raw(jaw_frame(40)))
        self.assertFalse(os.path.exists(self.base))              # nada se crea si no se graba
        import yaml
        ex = yaml.safe_load(_read(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml.example")))
        self.assertIs(ex["session"]["record_video"], False); self.assertIs(ex["session"]["record_overlay"], False)

    def test_sessions_gitignored(self):
        gi = _read(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".gitignore")).split()
        self.assertIn("sessions/", gi)

    def test_rec_hud(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
        img = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(rec.hud_text(), ""); self.assertEqual(int(rec.draw_rec(img.copy()).sum()), 0)
        rec.start(30)
        try:
            self.assertEqual(rec.hud_text(), "● REC")
            out = rec.draw_rec(img.copy()); self.assertGreater(int(out[..., 2].sum()), 0)
            self.assertEqual(int(out[..., 0].sum()), 0)          # rojo puro
        finally:
            rec.stop()
        self.assertEqual(rec.hud_text(), "")


class Files(Base):
    def test_writes_avi_jsonl_overlay(self):
        rec = self.record(12, overlay=True, overlay_max_fps=5)
        names = sorted(os.listdir(os.path.join(self.base, "video")))
        self.assertEqual(len(names), 3)
        for n in names:
            self.assertRegex(n, r"^\d{8}_\d{6}(_overlay\.avi|\.avi|\.jsonl)$")
        cap = cv2.VideoCapture(rec.paths["raw"]); k = 0
        while cap.read()[0]:
            k += 1
        self.assertEqual(k, 12); self.assertEqual(rec.written, 12); self.assertEqual(rec.dropped, 0)
        cap = cv2.VideoCapture(rec.paths["overlay"]); ok, f = cap.read()
        self.assertTrue(ok); self.assertEqual(f.shape[1], 640)
        lines = _read(rec.paths["jsonl"]).splitlines()
        self.assertEqual(len(lines), 12); r = json.loads(lines[3])
        self.assertEqual((r["i"], r["aruco"]), (3, 4)); self.assertEqual(r["eventos"][0]["tipo"], "vaso_ligado")

    @unittest.skipUnless(POSIX, "permisos POSIX")
    def test_permissions(self):
        old = os.umask(0o022)
        try:
            rec = self.record(5, overlay=True)
        finally:
            os.umask(old)
        vdir = os.path.join(self.base, "video")
        self.assertEqual(stat.S_IMODE(os.stat(self.base).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(vdir).st_mode), 0o700)
        for p in rec.paths.values():
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600, p)
            self.assertGreater(os.path.getsize(p), 0)

    def test_exclusive_creation(self):
        os.makedirs(os.path.join(self.base, "video"))
        p = os.path.join(self.base, "video", "x.avi")
        with private_open(p, "wb"):
            pass
        with self.assertRaises(FileExistsError):
            with private_open(p, "wb"):
                pass
        # dos grabaciones en el mismo segundo: la segunda no pisa la primera
        a = SessionRecorder({"record_video": True}, self.base, verbose=False); b = SessionRecorder({"record_video": True}, self.base, verbose=False)
        with mock.patch.object(R, "datetime") as dt:
            dt.now.return_value.strftime.return_value = "20261111_013000"
            a.start(30); b.start(30)
        a.stop(); b.stop()
        self.assertNotEqual(a.paths["raw"], b.paths["raw"]); self.assertTrue(b.stem.startswith("20261111_013000_"))

    @unittest.skipUnless(POSIX, "symlinks POSIX")
    def test_no_follow_symlink(self):
        os.makedirs(os.path.join(self.base, "video"))
        target = os.path.join(self.tmp.name, "fuera.txt")
        with open(target, "w"):
            pass
        link = os.path.join(self.base, "video", "20261111_013000.jsonl"); os.symlink(target, link)
        with self.assertRaises(OSError):
            with private_open(link, "w"):
                pass

    def test_never_blocks_drops_with_counter(self):
        rec = SessionRecorder({"record_video": True, "queue_frames": 2}, self.base, verbose=False)
        rec.start(30)
        gate = threading.Event(); real = rec._q.get
        with mock.patch.object(rec._q, "get", side_effect=lambda *a, **k: (gate.wait(), real(*a, **k))[1]):
            t0 = time.perf_counter()
            for _ in range(50):
                rec.submit_raw(jaw_frame(40))
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertGreaterEqual(rec.dropped, 45)
            gate.set()
        rec.stop()
        self.assertEqual(rec.written + rec.dropped, 50)


class Retention(Base):
    def _mk(self, vdir, stem, size, age_days, now):
        for ext in (".avi", ".jsonl"):
            p = os.path.join(vdir, stem + ext)
            with open(p, "wb") as f:
                f.write(b"x" * (size // 2))
            os.utime(p, (now - age_days * 86400, now - age_days * 86400))

    def test_prune_age_and_size(self):
        vdir = os.path.join(self.tmp.name, "v"); os.makedirs(vdir); now = time.time()
        self._mk(vdir, "20261001_100000", 1000, 20, now)        # > 14 dias
        self._mk(vdir, "20261105_100000", 1000, 6, now)
        self._mk(vdir, "20261108_100000", 1000, 3, now)
        self._mk(vdir, "20261110_100000", 1000, 1, now)
        with open(os.path.join(vdir, "notas.txt"), "w") as f:
            f.write("no es una grabacion")
        gb = 2500 / 1024 ** 3                                     # cabe 2 grabaciones
        d = prune(vdir, gb, 14, now=now)
        self.assertEqual(d, ["20261001_100000", "20261105_100000"])   # la vieja por edad y despues la mas antigua
        left = sorted(os.listdir(vdir))
        self.assertIn("notas.txt", left); self.assertIn("20261110_100000.avi", left); self.assertIn("20261108_100000.jsonl", left)

    def test_prune_keeps_current(self):
        vdir = os.path.join(self.tmp.name, "v"); os.makedirs(vdir); now = time.time()
        self._mk(vdir, "20261110_100000", 1000, 1, now)
        self.assertEqual(prune(vdir, 1e-9, 14, keep={"20261110_100000"}, now=now), [])

    def test_start_prunes_old(self):
        vdir = os.path.join(self.base, "video"); os.makedirs(vdir); now = time.time()
        self._mk(vdir, "20261001_100000", 100, 30, now)
        rec = self.record(2)
        self.assertIn("20261001_100000", rec.deleted)
        self.assertFalse(os.path.exists(os.path.join(vdir, "20261001_100000.avi")))


class Privacy(Base):
    def test_jsonl_has_no_personal_fields(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS
        from endotrainer.core.grasp import GraspMonitor
        from endotrainer import shared
        tr = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])}); g = GraspMonitor(shared.data()["grasp"])
        tr.update(jaw_frame(40), 54, 0.25, now=0.0)
        rec = SessionRecorder({"record_video": True}, os.path.abspath(self.base), verbose=False); rec.start(30)
        idx = rec.submit_raw(jaw_frame(40))
        rec.log_frame(frame_record(idx, 0.0, tr, g, 3, {"color_hsv": 1.0},
                                   [{"t": 0, "tipo": "x", "usuario": "oswaldo", "ruta": "/home/x", "archivo": "C:\\\\Users\\\\x"}]))
        rec.stop()
        txt = _read(rec.paths["jsonl"])
        rows = [json.loads(l) for l in txt.splitlines()]
        allowed = {"i", "t", "blobs", "apertura_px", "mordazas", "held", "pinza", "holding", "aruco", "ms", "eventos"}
        for r in rows:
            self.assertLessEqual(set(r), allowed)
        for bad in (getpass.getuser(), socket.gethostname(), self.tmp.name, os.path.expanduser("~"), "/home/", "Users", "oswaldo"):
            if bad and len(bad) > 2:
                self.assertNotIn(bad, txt, bad)
        self.assertEqual(rows[0]["eventos"], [{"t": 0, "tipo": "x"}])
        rep = json.dumps(rec.report())
        self.assertNotIn(self.tmp.name, rep)


class SecureMode(Base):
    def test_env_refuses(self):
        for v in ("1", "true", "on"):
            with mock.patch.dict(os.environ, {R.SECURE_ENV: v}):
                self.assertTrue(secure_mode_active())
                rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
                self.assertFalse(rec.start(30)); self.assertFalse(rec.active)
                self.assertIn("login", rec.refused); self.assertEqual(rec.report()["negada"], rec.refused)
        self.assertFalse(os.path.exists(os.path.join(self.base, "video")))

    def test_runtime_flag_refuses(self):
        set_secure_mode(True)
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
        self.assertFalse(rec.start(30)); self.assertIsNone(rec.submit_raw(jaw_frame(40)))
        set_secure_mode(False)
        self.assertFalse(secure_mode_active())

    def test_refusal_is_logged(self):
        set_secure_mode(True)
        with mock.patch("builtins.print") as p:
            SessionRecorder({"record_video": True}, self.base).start(30)
        self.assertTrue(any("NO se graba" in " ".join(map(str, c.args)) for c in p.call_args_list))


class CameraHook(Base):
    def test_capture_hook_index(self):
        from endotrainer.core.camera import Camera
        cam = Camera(test=True, width=320, height=180)
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(30)
        cam.on_frame = rec.submit_raw
        for _ in range(3):
            cam.read()
        self.assertEqual(cam.frame_index, 2); self.assertIsNotNone(cam.frame_t)
        cam.on_frame = None; rec.stop()
        self.assertEqual(rec.written, 3)
        cam2 = Camera(test=True, width=320, height=180); cam2.read()
        self.assertIsNone(cam2.frame_index)                       # sin grabacion: nada cambia


class Replay(Base):
    def test_replay_synthetic_avi(self):
        import tools.replay_video as RV
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(10)
        seq = [40] * 10 + [0] * 10 + [40] * 10 + [None] * 3 + [40] * 7
        for k, gap in enumerate(seq):
            idx = rec.submit_raw(jaw_frame(gap), rec._t0 + k / 10)
            rec.log_frame({"i": idx, "t": k / 10})
        rec.stop()
        res = RV.replay(rec.paths["raw"], {}, None, None, rec.paths["jsonl"])
        self.assertEqual(res["frames_video"], len(seq))
        q = res["calidad_tracking"]["por_mano"]["derecha"]
        self.assertGreater(q["blobs_pct"]["2"], 40); self.assertGreater(q["blobs_pct"]["0"], 0)
        self.assertGreaterEqual(res["pinza"]["agarres_por_mano"].get("derecha", 0), 1)
        self.assertEqual(res["calidad_tracking"]["duracion_s"], 3.9)      # tiempos del JSONL
        res2 = RV.replay(rec.paths["raw"], {}, None, None, rec.paths["jsonl"])
        self.assertEqual(RV.compare(res, res2), {})                         # determinista
        res3 = RV.replay(rec.paths["raw"], {"jaw_robust": True}, None, None, rec.paths["jsonl"])
        self.assertIsInstance(RV.compare(res, res3), dict)


class ReviewM1(Base):
    """M1: carpetas revisadas con lstat, subcarpeta privada por sesion e identidad del archivo tras release()."""
    @unittest.skipUnless(POSIX, "symlinks POSIX")
    def test_symlinked_video_dir_refused(self):
        os.makedirs(self.base); target = os.path.join(self.tmp.name, "fuera"); os.makedirs(target)
        os.symlink(target, os.path.join(self.base, "video"))
        with mock.patch("builtins.print") as p:
            rec = SessionRecorder({"record_video": True}, self.base)
            self.assertFalse(rec.start(30))
        self.assertIn("enlace", rec.refused); self.assertEqual(os.listdir(target), [])
        self.assertTrue(any("NO se graba" in " ".join(map(str, c.args)) for c in p.call_args_list))

    @unittest.skipUnless(POSIX, "symlinks POSIX")
    def test_symlinked_base_dir_refused(self):
        target = os.path.join(self.tmp.name, "fuera"); os.makedirs(target); os.symlink(target, self.base)
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
        self.assertFalse(rec.start(30)); self.assertIn("enlace", rec.refused)
        self.assertEqual(os.listdir(target), [])                 # N1: no se crea video/ en el destino del enlace

    @unittest.skipUnless(POSIX, "permisos POSIX")
    def test_group_writable_video_dir_refused(self):
        vdir = os.path.join(self.base, "video"); os.makedirs(vdir); os.chmod(self.base, 0o700); os.chmod(vdir, 0o770)
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
        self.assertFalse(rec.start(30)); self.assertIn("grupo", rec.refused); self.assertEqual(os.listdir(vdir), [])

    @unittest.skipUnless(POSIX, "uid POSIX")
    def test_foreign_owner_refused(self):
        os.makedirs(os.path.join(self.base, "video"))
        with mock.patch.object(os, "geteuid", return_value=os.geteuid() + 1):
            rec = SessionRecorder({"record_video": True}, self.base, verbose=False)
            self.assertFalse(rec.start(30))
        self.assertIn("usuario", rec.refused)

    def test_records_in_private_subdir_then_moves(self):
        rec = SessionRecorder({"record_video": True, "record_overlay": True}, self.base, verbose=False)
        self.assertTrue(rec.start(15)); vdir = os.path.join(self.base, "video")
        tmpdir = os.path.dirname(rec.paths["raw"])
        self.assertTrue(os.path.basename(tmpdir).startswith(R.TMP_PREFIX)); self.assertEqual(os.path.dirname(tmpdir), vdir)
        if POSIX:
            self.assertEqual(stat.S_IMODE(os.stat(tmpdir).st_mode), 0o700)
        for _ in range(3):
            rec.submit_raw(jaw_frame(40))
        rec.stop()
        self.assertFalse(os.path.exists(tmpdir))
        for k, p in rec.paths.items():
            self.assertEqual(os.path.dirname(p), vdir, k); self.assertTrue(os.path.isfile(p))
        self.assertEqual(rec.written, 3); self.assertEqual(rec.report()["archivos_descartados"], [])

    def test_replaced_file_is_discarded(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        raw = rec.paths["raw"]; other = raw + ".otro"
        with open(other, "wb"):                     # otro archivo (otro inodo, mismo 0600) en lugar del de private_open
            pass
        os.chmod(other, 0o600); os.replace(other, raw)
        rec.submit_raw(jaw_frame(40)); rec.stop()
        self.assertNotIn("raw", rec.paths); self.assertIn("raw", rec.discarded)
        self.assertTrue(any("sustituido" in e for e in rec.errors))
        self.assertTrue(os.path.isfile(rec.paths["jsonl"]))                  # el JSONL bueno se conserva
        self.assertFalse(any(n.endswith(".avi") for n in os.listdir(os.path.join(self.base, "video"))))

    @unittest.skipUnless(POSIX, "symlinks POSIX")
    def test_symlink_swap_is_discarded_not_moved(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        target = os.path.join(self.tmp.name, "otro.avi")
        with open(target, "wb"):
            pass
        raw = rec.paths["raw"]; os.remove(raw); os.symlink(target, raw)
        rec.submit_raw(jaw_frame(40)); rec.stop()
        self.assertIn("raw", rec.discarded); self.assertTrue(any("no es un archivo normal" in e for e in rec.errors))
        vdir = os.path.join(self.base, "video")
        self.assertFalse(any(os.path.islink(os.path.join(vdir, n)) or n.endswith(".avi") for n in os.listdir(vdir)))

    @unittest.skipUnless(POSIX, "permisos POSIX")
    def test_mode_change_is_discarded(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        os.chmod(rec.paths["raw"], 0o644)
        rec.submit_raw(jaw_frame(40)); rec.stop()
        self.assertIn("raw", rec.discarded); self.assertTrue(any("0600" in e for e in rec.errors))

    def test_finalize_never_overwrites(self):
        with mock.patch.object(R, "datetime") as dt:
            dt.now.return_value.strftime.return_value = "20261111_013000"
            rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        dst = os.path.join(self.base, "video", "20261111_013000.avi")
        with open(dst, "wb") as f:                  # aparece un archivo con el nombre final durante la grabacion
            f.write(b"previo")
        rec.submit_raw(jaw_frame(40)); rec.stop()
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), b"previo")
        self.assertTrue(rec.stem.startswith("20261111_013000_")); self.assertTrue(os.path.isfile(rec.paths["raw"]))

    def test_stale_tmp_dirs_pruned_by_age(self):
        vdir = os.path.join(self.base, "video"); os.makedirs(vdir, mode=0o700); now = time.time()
        old = os.path.join(vdir, R.TMP_PREFIX + "viejo"); os.makedirs(old, mode=0o700)
        fresh = os.path.join(vdir, R.TMP_PREFIX + "nuevo"); os.makedirs(fresh, mode=0o700)
        for d, age in ((old, 30), (fresh, 1)):
            p = os.path.join(d, "20261001_100000.avi")
            with open(p, "wb") as f:
                f.write(b"x")
            for q in (p, d):
                os.utime(q, (now - age * 86400, now - age * 86400))
        self.assertEqual(R.prune_stale_tmp(vdir, 14, now=now), [R.TMP_PREFIX + "viejo"])
        self.assertFalse(os.path.exists(old)); self.assertTrue(os.path.exists(fresh))


class ReviewM2(Base):
    def test_stop_keeps_just_recorded_session_over_limit(self):
        vdir = os.path.join(self.base, "video"); os.makedirs(vdir, mode=0o700); now = time.time()
        Retention._mk(self, vdir, "20261001_100000", 1000, 1, now)
        rec = self.record(5, max_total_gb=1e-9)                  # todo supera el limite
        self.assertIn("20261001_100000", rec.deleted)           # la vieja si se borra
        self.assertNotIn(rec.stem, rec.deleted)
        for p in rec.paths.values():
            self.assertTrue(os.path.isfile(p), p)
        cap = cv2.VideoCapture(rec.paths["raw"]); k = 0
        while cap.read()[0]:
            k += 1
        self.assertEqual(k, 5)


class ReviewB1(Base):
    def test_secure_mode_mid_session_stops_cleanly(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        for i in range(3):
            rec.log_frame({"i": rec.submit_raw(jaw_frame(40)), "t": i})
        set_secure_mode(True)
        with mock.patch("builtins.print") as p:
            rec.verbose = True
            self.assertIsNone(rec.submit_raw(jaw_frame(40)))
        self.assertFalse(rec.active); self.assertIn("login", rec.refused)
        self.assertTrue(any("detenida" in " ".join(map(str, c.args)) for c in p.call_args_list))
        rec.log_frame({"i": 99}); rec.verbose = False; rec.stop()
        self.assertEqual(rec.written, 3); self.assertEqual(len(_read(rec.paths["jsonl"]).splitlines()), 3)
        self.assertEqual(rec.report()["negada"], rec.refused)

    def test_env_secure_mid_session_via_log_frame(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        rec.submit_raw(jaw_frame(40))
        with mock.patch.dict(os.environ, {R.SECURE_ENV: "1"}):
            rec.log_frame({"i": 0})
            self.assertFalse(rec.active)
        rec.stop()
        self.assertEqual(_read(rec.paths["jsonl"]), ""); self.assertIn("login", rec.refused)


class ReviewB3(Base):
    def test_stuck_writer_handles_not_closed_underneath(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        rec.join_timeout = 0.2; gate = threading.Event(); real = rec._open_writer
        sess = rec._sess
        with mock.patch.object(rec, "_open_writer", side_effect=lambda *a: (gate.wait(10), real(*a))[1]):
            rec.submit_raw(jaw_frame(40)); rec.log_frame({"i": 0})
            time.sleep(0.1)
            rec.stop()
            self.assertTrue(rec._thr.is_alive())
            self.assertTrue(any("no termino" in e for e in rec.errors))
            self.assertFalse(sess.jsonl.closed)                  # stop() no lo cerro por debajo
            self.assertTrue(os.path.isdir(sess.tmpdir))
            gate.set()
            self.assertTrue(sess.finished.wait(10))
        self.assertTrue(sess.jsonl.closed); self.assertFalse(os.path.exists(sess.tmpdir))
        self.assertEqual(rec.written, 1); self.assertTrue(os.path.isfile(rec.paths["raw"]))


class ReviewOptional(Base):
    def test_queue_byte_cap(self):
        self.assertAlmostEqual(R.DEFAULTS["queue_max_mb"] * 1024 ** 2, 64 * 1920 * 1080 * 3, delta=1024 ** 2 * 0.1)
        f = jaw_frame(40); mb = 2.5 * f.nbytes / 1024 ** 2               # caben 2 frames por bytes (la cuenta da 64)
        rec = SessionRecorder({"record_video": True, "queue_max_mb": mb}, self.base, verbose=False); rec.start(30)
        gate = threading.Event(); real = rec._q.get
        with mock.patch.object(rec._q, "get", side_effect=lambda *a, **k: (gate.wait(), real(*a, **k))[1]):
            for _ in range(10):
                rec.submit_raw(f)
            self.assertLessEqual(rec._qbytes, mb * 1024 ** 2)
            self.assertGreaterEqual(rec.dropped, 7)
            gate.set()
        rec.stop()
        self.assertEqual(rec.written + rec.dropped, 10); self.assertEqual(rec._qbytes, 0)

    def test_secure_env_fails_closed(self):
        for v in ("1", "true", "TRUE", "yes", "2", "abc", "enabled", "si"):
            with mock.patch.dict(os.environ, {R.SECURE_ENV: v}):
                self.assertTrue(secure_mode_active(), v)
        for v in ("", "0", "false", "False", " FALSE ", " 0 "):
            with mock.patch.dict(os.environ, {R.SECURE_ENV: v}):
                self.assertFalse(secure_mode_active(), v)

    def test_single_sessions_dir_source(self):
        from types import SimpleNamespace
        from endotrainer.sim3d import app3d
        self.assertEqual(R.sessions_dir(None), "sessions"); self.assertEqual(R.sessions_dir({"sessions_dir": "x"}), "x")
        d = os.path.join(self.tmp.name, "mis_sesiones")
        sim = SimpleNamespace(report=lambda: {}, recorder=None, sessions_dir=d)
        with mock.patch("builtins.print"):
            app3d.save_report(sim)
        self.assertTrue(any(n.startswith("sesion3d_") for n in os.listdir(d)))


class ReviewN(Base):
    def test_n2_writer_crash_stops_recording(self):
        rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        rec.log_frame({"i": 0})
        with mock.patch.object(rec, "_open_writer", side_effect=RuntimeError("codec")), mock.patch("builtins.print") as p:
            rec.verbose = True
            rec.submit_raw(jaw_frame(40))
            rec._thr.join(5)
        self.assertFalse(rec._thr.is_alive())
        self.assertFalse(rec.active); self.assertEqual(rec.hud_text(), "")           # REC se apaga
        self.assertIsNone(rec.submit_raw(jaw_frame(40)))                             # ya no se encola nada
        self.assertIn("RuntimeError", rec.errors)
        self.assertTrue(any("fallo" in " ".join(map(str, c.args)) for c in p.call_args_list))
        rec.verbose = False; rec.stop()
        self.assertTrue(os.path.isfile(rec.paths["jsonl"]))                         # lo grabado se conserva
        self.assertEqual(len(_read(rec.paths["jsonl"]).splitlines()), 1)

    def test_n3_move_noclobber_primitive(self):
        d = os.path.join(self.tmp.name, "m"); os.makedirs(d)
        a, b = os.path.join(d, "a"), os.path.join(d, "b")
        for p_, data in ((a, b"nuevo"), (b, b"previo")):
            with open(p_, "wb") as f:
                f.write(data)
        with self.assertRaises(FileExistsError):
            SessionRecorder._move_noclobber(a, b)
        with open(b, "rb") as f:
            self.assertEqual(f.read(), b"previo")
        self.assertTrue(os.path.exists(a))
        c = os.path.join(d, "c"); SessionRecorder._move_noclobber(a, c)
        self.assertFalse(os.path.exists(a)); self.assertTrue(os.path.isfile(c))

    def test_n3_race_on_final_name_falls_back_to_suffix(self):
        with mock.patch.object(R, "datetime") as dt:
            dt.now.return_value.strftime.return_value = "20261111_013000"
            rec = SessionRecorder({"record_video": True}, self.base, verbose=False); rec.start(15)
        vdir = os.path.join(self.base, "video")
        dst = os.path.join(vdir, "20261111_013000.jsonl")       # aparece DESPUES de la comprobacion (carrera simulada)
        with open(dst, "wb") as f:
            f.write(b"previo")
        rec.submit_raw(jaw_frame(40))
        with mock.patch.object(rec, "_stem_taken", return_value=False):
            rec.stop()
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), b"previo")                  # nunca se pisa
        self.assertEqual(rec.stem, "20261111_013000_1")
        self.assertFalse(os.path.exists(os.path.join(vdir, "20261111_013000.avi")))   # el AVI ya movido se deshizo
        for p_ in rec.paths.values():
            self.assertEqual(os.path.dirname(p_), vdir); self.assertTrue(os.path.isfile(p_))
        self.assertEqual(rec.written, 1)


if __name__ == "__main__":
    unittest.main()
