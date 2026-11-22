"""1.5 (build aislado de evaluacion iso-1.5-1.2): vision en un hilo dedicado.

VisionWorker ejecuta Sim3D.vision_stage (reescalado, pose ArUco de la hoja, tracker de color, collar, GraspMonitor,
calidad del tracking y eje del vastago) en el hilo "vision", mientras el hilo principal hace fisica (Taichi), render
(OpenGL: el contexto GL vive en el hilo principal) y HUD del frame anterior. Pipeline de profundidad 1:

    exchange(job_N) -> espera el resultado de job_{N-1}, entrega job_N al hilo y devuelve el resultado de N-1.

Garantias (ver tests/test_vision_worker.py):
  * Cada job enviado produce exactamente UN resultado y se devuelve exactamente UNA vez (nunca se puntua dos veces
    la misma imagen ni se pierde una ya enviada). seq de job y resultado coinciden.
  * Sin buffers compartidos mutables: el job (frame, now, meta, copia del raton) pasa al hilo por el slot protegido
    por la Condition y el hilo devuelve un dict NUEVO; el traspaso de propiedad ocurre bajo el lock. El hilo
    principal no escribe en el frame enviado.
  * El estado vivo del tracker/registrador/grasp solo lo escribe vision_stage, que toma sim.vision_lock (RLock); el
    hilo principal toma el mismo lock para leerlo (HUD, informe, registro de la grabacion, tecla r).
  * Una excepcion en el hilo se re-lanza en el hilo principal en el siguiente exchange (como en el camino secuencial).
  * stop(): sin job nuevo, el hilo termina tras el job en curso; join con timeout; daemon (nunca bloquea la salida).
  * Si el hilo no termina un job en timeout_s, exchange devuelve None SIN aceptar el job nuevo (no se puntua nada en
    ese frame: la guardia de imagen congelada / puntuacion en pausa de live_frame sigue valiendo).
"""
import threading
import time

import cv2


class VisionWorkerError(RuntimeError):
    pass


class VisionWorker:
    def __init__(self, fn, name="vision", timeout_s=2.0):
        self._fn = fn; self.timeout_s = float(timeout_s)
        self._cond = threading.Condition()
        self._job = None; self._result = None; self._has_result = False; self._busy = False; self._err = None
        self._stopping = False
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.submitted = self.completed = self.returned = self.timeouts = 0
        self.vision_ms = []                       # duracion de cada job en el hilo (informe)
        self._seq = 0

    # ------------------------------------------------------------------ ciclo de vida
    def start(self):
        self._thread.start()
        return self

    @property
    def alive(self):
        return self._thread.is_alive()

    def stop(self, timeout=2.0):
        """Pide parar y espera al hilo. Devuelve True si el hilo termino. Un resultado no recogido se descarta (no se
        puntua): solo ocurre al salir."""
        with self._cond:
            self._stopping = True; self._job = None; self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    # ------------------------------------------------------------------ hilo
    def _loop(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._job is not None or self._stopping)
                if self._stopping:
                    self._busy = False; self._cond.notify_all()
                    return
                job, self._job = self._job, None
            t0 = time.perf_counter(); res = err = None
            try:
                res = self._fn(job)
            except BaseException as e:  # noqa: se re-lanza en el hilo principal
                err = e
            with self._cond:
                if isinstance(res, dict):
                    res.setdefault("seq", job.get("seq"))
                self._result, self._has_result, self._err = res, err is None, err
                self._busy = False; self.completed += 1
                self.vision_ms.append((time.perf_counter() - t0) * 1000)
                if len(self.vision_ms) > 600:
                    del self.vision_ms[:-600]
                self._cond.notify_all()

    # ------------------------------------------------------------------ hilo principal
    def exchange(self, job):
        """Entrega job (dict) y devuelve el resultado del job anterior (None la primera vez o si el anterior no
        termino en timeout_s; en ese caso job NO se acepta)."""
        with self._cond:
            if self._stopping or not self._thread.is_alive():
                raise VisionWorkerError("VisionWorker parado")
            if self._busy and not self._cond.wait_for(lambda: not self._busy, timeout=self.timeout_s):
                self.timeouts += 1
                return None
            if self._err is not None:
                e, self._err = self._err, None
                raise VisionWorkerError(f"error en el hilo de vision: {e!r}") from e
            res = None
            if self._has_result:
                res, self._result, self._has_result = self._result, None, False
                self.returned += 1
            self._seq += 1; job = dict(job); job["seq"] = self._seq
            self._job = job; self._busy = True; self.submitted += 1
            self._cond.notify_all()
        return res

    def poll(self):
        """1.3.42 (bucle desacoplado >30 FPS): recoge el resultado listo SIN bloquear (o None si aun corre)."""
        with self._cond:
            if self._err is not None:
                e, self._err = self._err, None
                raise VisionWorkerError(f"error en el hilo de vision: {e!r}") from e
            if self._has_result:
                res, self._result, self._has_result = self._result, None, False
                self.returned += 1
                return res
            return None

    def try_submit(self, job):
        """1.3.42 (bucle desacoplado): entrega job si el hilo esta libre (NO bloquea). Devuelve True si se acepto."""
        with self._cond:
            if self._stopping or not self._thread.is_alive():
                raise VisionWorkerError("VisionWorker parado")
            if self._busy or self._job is not None:
                return False
            self._seq += 1; job = dict(job); job["seq"] = self._seq
            self._job = job; self._busy = True; self.submitted += 1
            self._cond.notify_all()
            return True

    def info(self):
        v = sorted(self.vision_ms)
        return {"hilo": True, "enviados": self.submitted, "completados": self.completed, "devueltos": self.returned,
                "timeouts": self.timeouts, "vision_ms_medio": round(sum(v) / len(v), 2) if v else None,
                "vision_ms_p95": round(v[int(0.95 * (len(v) - 1))], 2) if v else None}


def vision_worker_on(local_cfg):
    """config.yaml tracking.vision_worker: on|off (bool YAML). Default OFF (1.3.38; ON en 1.3.37): sin la clave la vision
    corre secuencial (sin +1 frame de latencia). Para encender el hilo: tracking: {vision_worker: on}."""
    v = ((local_cfg or {}).get("tracking") or {}).get("vision_worker", "off")
    s = ("on" if v else "off") if isinstance(v, bool) else str(v).strip().lower()
    return s in ("on", "true", "1", "yes")


def live_frame_worker(sim, worker, raw, now, fresh, previous=None, meta=None):
    """Como camera.live_frame pero con la vision en el hilo VisionWorker. Devuelve (out, puntuado, meta_del_out).

    fresh=False: no se envia nada ni se llama a la simulacion (imagen congelada + PUNTUACION EN PAUSA, igual que
    live_frame). fresh=True: se envia este frame y se simula/dibuja el ANTERIOR (su raw, su now y su meta de
    grabacion viajan con el resultado). Sin resultado (primer frame o timeout): se muestra el ultimo out, sin
    puntuar."""
    if not fresh:
        out = (previous if previous is not None else raw).copy()
        cv2.putText(out, "IMAGEN CONGELADA / SIN IMAGEN NUEVA - PUNTUACION EN PAUSA",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        return out, False, None
    m = sim.mouse
    rec = getattr(sim, "recorder", None)
    job = {"raw": raw, "now": now, "scripted": False, "tips_given": False, "meta": meta,
           "mouse": {"hand": m.get("hand"), "enabled": m.get("enabled"), "px": m.get("px")},
           "record": bool(rec is not None and getattr(rec, "active", False)),   # Sec H1: instantanea para el JSONL
           "epoch": getattr(sim, "vision_epoch", 0)}                             # Phys: epoca de reinicio al enviar
    vis = worker.exchange(job)
    if getattr(sim, "_reset_pendiente", False) is True:
        # Phys 1.3.38: r esta pendiente (el lock estaba ocupado): lo que devuelve vision es de ANTES de r; no se puntua
        # ni se simula hasta que _apply_pending_keys aplique el reinicio (el resultado se descarta).
        sim.vision_reset_pend_drops = getattr(sim, "vision_reset_pend_drops", 0) + 1
        return (previous if previous is not None else raw).copy(), False, None
    if vis is None:
        return (previous if previous is not None else raw).copy(), False, None
    if vis.get("descartado_epoca"):        # lo descarto vision_stage (ya contado): job anterior a la tecla r
        return (previous if previous is not None else raw).copy(), False, None
    if vis.get("epoch", getattr(sim, "vision_epoch", 0)) != getattr(sim, "vision_epoch", 0):
        # el job termino antes de r pero se devuelve despues: su resultado es de la sesion anterior (agarre fantasma)
        sim.vision_epoch_drops_main = getattr(sim, "vision_epoch_drops_main", 0) + 1
        return (previous if previous is not None else raw).copy(), False, None
    return sim.frame_from_vision(vis), True, vis.get("meta")
