"""fisica-perf: optimizaciones de rendimiento de fisica y HUD, cada una tras un kill switch.

config.yaml -> sim3d_gpu.fisica_perf.<clave>: on | off. Un valor invalido vuelve al default con aviso.
Ninguna cambia el resultado: solo se activan por defecto las que dan posiciones (pos_hash), imagen de render,
eventos y puntuacion identicos bit a bit al camino original en la caja (CPU x64). Ver runs/fisica_perf_20261111.md.

  hud_panel       B  HUD: una sola mezcla float32 para todo el panel de lineas (mascara compuesta) en vez de
                     una por linea; identica bit a bit si las mascaras no se solapan (si se solapan, cae al camino
                     por linea).
  kernel_subpaso  C  XPBD: un kernel por subpaso (predict + 8 colores + colisiones). OFF: no hay CUDA en la caja;
                     pendiente de medir en el PC con GPU (CPU x64: identico bit a bit, sin ganancia).
  puntas_args     D  XPBD: las puntas (actual/anterior/radio) se guardan en el host y se suben en UNA llamada con
                     argumentos escalares; sin to_numpy + 3 from_numpy por paso. Los kernels no cambian.
  dist_vec        G  Distancia a estructuras criticas vectorizada por estructura (todos los segmentos a la vez, con
                     el mismo nucleo de producto escalar que seg_dist). ON: eventos de invasion y puntuacion
                     identicos en replay de pelvis/colecisto/anastomosis.
  solape_gpu      E  Sin ti.sync al final del paso: la CPU sigue (deteccion, logica) mientras la GPU integra; se
                     sincroniza al leer posiciones. OFF por defecto. El timer de calidad adaptativa mide del
                     lanzamiento al final de la sincronizacion.
  ray_mt          1.3.34 EXPERIMENTAL, OFF: Tissue3D.surface_point por interseccion rayo-triangulo vectorizada
                     (Moller-Trumbore + prefiltro AABB) en vez del heightfield 72x72 + marcha de 0,5 mm. NO da el
                     mismo punto (es la superficie real, ~0,25 mm en malla media y hasta ~2 cm en 'baja'): cambia el
                     agarre/profundidad, por eso queda off hasta validarlo con EndoPhys.
  normales_kernel 1.2 (build aislado de evaluacion iso-1.5-1.2): normales por vertice del tejido calculadas en un
                     kernel Taichi (XPBDSolver.vertex_normals) sobre el campo de posiciones del solver, en vez de
                     np.cross + bincount en el host (render_gl.vertex_normals). Gather por vertice (CSR vertice->caras
                     reconstruido solo al cambiar la topologia): sin atomicos, determinista, mismo orden de suma que
                     bincount y acumulacion f64 donde el arch la soporta (CPU/CUDA; f32 en Vulkan/Metal). Igual a
                     v1.3.33 dentro de tolerancia (ver tests/test_normales_kernel.py). OFF por defecto en 1.3.38 (fue ON en 1.3.37):
                     para encenderlo, normales_kernel: on).
  colision_csr    1.3.43 (de la 1.3.42 de Oswaldo), OFF: colision tejido-estructuras con una lista CSR por vertice de los
                     segmentos cercanos a su posicion de reposo (bola de 45 mm; si el vertice sale de la bola se usan
                     todos). Mismo resultado que la fuerza bruta (tests/test_v1_3_43.py); off hasta revision EndoPhys.
  home_local      1.3.71, OFF: tras desactivar tets (diseccion, desgarro), si los vertices vivos de esos tets siguen conectados entre si
                     (BFS local con presupuesto) la particion de componentes no cambia y se evita la re-etiquetacion completa de
                     XPBDSolver.home_desconectar (~60-90 ms por baja en ultra). Mascara de home identica (tests/test_v1_3_71.py).
"""
FISICA_PERF_DEFAULT = {"hud_panel": "on", "kernel_subpaso": "off", "puntas_args": "on", "dist_vec": "on",
                       "solape_gpu": "off", "ray_mt": "off", "normales_kernel": "off", "colision_csr": "off",
                       "home_local": "off"}


def fisica_perf_cfg(raw):
    """dict de config (o None) -> ({clave: 'on'|'off'}, avisos). Claves desconocidas: aviso y se ignoran."""
    out = dict(FISICA_PERF_DEFAULT); avisos = []
    for k, v in (raw or {}).items():
        if k not in FISICA_PERF_DEFAULT:
            avisos.append(f"fisica_perf: clave desconocida '{k}' (se ignora)"); continue
        s = ("on" if v else "off") if isinstance(v, bool) else str(v).strip().lower()   # YAML 1.1: on/off -> bool
        if s not in ("on", "off"):
            avisos.append(f"fisica_perf.{k}: valor '{v}' invalido (on|off); se usa {FISICA_PERF_DEFAULT[k]}")
            s = FISICA_PERF_DEFAULT[k]
        out[k] = s
    return out, avisos


def fp_on(cfg, key):
    """cfg = config del procedimiento (self.c / tissue.cfg). Sin seccion fisica_perf -> defaults."""
    fp = (cfg or {}).get("fisica_perf")
    if not isinstance(fp, dict) or set(fp) != set(FISICA_PERF_DEFAULT):
        fp = fisica_perf_cfg(fp if isinstance(fp, dict) else None)[0]
    return fp[key] == "on"


# ------------------------------------------------------------------ E (solape_gpu)
def paso_solver(tejido, dt, tips, tr, owners):
    """Paso del solver + timer sim_ms del tejido. Sin solape: como siempre (ti.sync dentro de step y sim_ms al
    momento). Con solape_gpu: no sincroniza; guarda el instante de lanzamiento y sync_fisica() (al leer
    posiciones, antes de leer campos del solver o al empezar el paso siguiente) espera a la GPU y anota en sim_ms el
    tiempo de lanzamiento -> fin de la sincronizacion. Si la GPU es el cuello de botella (el caso que importa para la
    calidad adaptativa) ese intervalo es el coste real del paso; si la CPU tarda mas, lo sobrestima (nunca lo
    subestima, asi que _adapt no sube subpasos de mas). Las lecturas de campos (to_numpy) de Taichi esperan a los
    kernels previos en orden: el resultado fisico no cambia."""
    import time
    sync_fisica(tejido)
    solape = tejido.__dict__.get("_solape")
    if solape is None:
        solape = tejido._solape = fp_on(tejido.cfg, "solape_gpu")
    t0 = time.perf_counter()
    tejido.solver.step(dt, tejido.substeps, tips, tr, owners, sync=not solape)
    tejido._pos = None
    if solape:
        tejido._fis_t0 = t0
    else:
        tejido.sim_ms.append((time.perf_counter() - t0) * 1000)


def sync_fisica(tejido):
    """E: si hay un paso lanzado sin sincronizar, ti.sync() y anota sim_ms. No-op en el resto de casos."""
    t0 = tejido.__dict__.get("_fis_t0")
    if t0 is not None:
        import time
        import taichi as ti
        ti.sync(); tejido._fis_t0 = None
        tejido.sim_ms.append((time.perf_counter() - t0) * 1000)
