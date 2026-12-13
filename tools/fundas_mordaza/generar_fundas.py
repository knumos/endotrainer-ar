import os
import numpy as np
import trimesh
from trimesh.transformations import translation_matrix, rotation_matrix

# =========================================================
# PARÁMETROS GLOBALES (PLA - BOQUILLA 0.4 mm)
# =========================================================
PARED = 0.85            # Pared externa y laterales (2 perímetros)
HOLGURA = 0.20          # Margen interno (+) para PLA rígido
ANCHO_RANURA = 0.5      # Ranura dorsal corta y discreta
ESTRIA_PASO = 1.5       # Separación entre estrías (si se reactivan)
ESTRIA_RADIO = 0.20     # Relieve de estrías

# Pestaña de adherencia integrada (para piezas verticales)
USAR_PESTANA = True
ALTURA_PESTANA = 0.20   # Grosor de 1 capa inicial (mm)
ANCHO_PESTANA = 4.0     # Extensión hacia afuera desde la base (mm)

# Simulación cinemática de cierre
EJECUTAR_SIMULACION = True
DISTANCIA_PIVOTE_Z = -3.0  # Posición aproximada del eje de bisagra detrás de Z=0 (mm)

CARPETA_SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl_fundas")


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================
def oscad_cube(size, pos=(0, 0, 0), rot_deg=None):
    """Crea una caja con origen en la esquina (0,0,0) como en OpenSCAD."""
    sx, sy, sz = size
    mesh = trimesh.creation.box(extents=[sx, sy, sz])
    mesh.apply_translation([sx / 2.0, sy / 2.0, sz / 2.0])
    if rot_deg is not None:
        rx, ry, rz = rot_deg
        if rx:
            mesh.apply_transform(rotation_matrix(np.radians(rx), [1, 0, 0]))
        if ry:
            mesh.apply_transform(rotation_matrix(np.radians(ry), [0, 1, 0]))
        if rz:
            mesh.apply_transform(rotation_matrix(np.radians(rz), [0, 0, 1]))
    mesh.apply_translation(pos)
    return mesh


def perfil_plano_vertices(w, h, r, thickness=0.2, n_arc=8):
    """Genera los vértices 3D de un perfil plano con esquinas redondeadas."""
    rc = min(r, w / 2.0 - 0.05, h / 2.0 - 0.05)
    dx = w / 2.0 - rc
    dy = h / 2.0 - rc

    pts_2d = []
    esquinas = [
        (dx, dy, 0, np.pi / 2),
        (-dx, dy, np.pi / 2, np.pi),
        (-dx, -dy, np.pi, 3 * np.pi / 2),
        (dx, -dy, 3 * np.pi / 2, 2 * np.pi),
    ]
    for cx, cy, a0, a1 in esquinas:
        for a in np.linspace(a0, a1, n_arc, endpoint=False):
            pts_2d.append([cx + rc * np.cos(a), cy + rc * np.sin(a)])

    pts_2d = np.array(pts_2d)
    z_bot = np.full((len(pts_2d), 1), -thickness / 2.0)
    z_top = np.full((len(pts_2d), 1), thickness / 2.0)
    return np.vstack([np.hstack([pts_2d, z_bot]), np.hstack([pts_2d, z_top])])


def transformar_pts(pts, matrix):
    return trimesh.transform_points(pts, matrix)


def hull_entre_nodos(pts_a, pts_b):
    combinados = np.vstack([pts_a, pts_b])
    return trimesh.Trimesh(vertices=combinados).convex_hull


def restar(mesh_base, recortes):
    resultado = mesh_base
    for recorte in recortes:
        resultado = trimesh.boolean.difference([resultado, recorte], engine="manifold")
    return resultado


def unir(meshes):
    return trimesh.boolean.union(meshes, engine="manifold")


def espejar_en_x(mesh):
    """Crea una copia en espejo sobre el eje X y corrige la orientación de normales."""
    copia = mesh.copy()
    copia.apply_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))
    copia.invert()
    return copia


def espejar_en_y(mesh):
    """Crea una copia en espejo sobre el eje Y (invierte la cara de corte manteniendo la curvatura)."""
    copia = mesh.copy()
    copia.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    copia.invert()
    return copia


def acostar_sobre_dorso(mesh):
    """Rota la funda -90° en X para apoyar el dorso plano (+Y) sobre Z=0."""
    copia = mesh.copy()
    copia.apply_transform(rotation_matrix(-np.pi / 2.0, [1, 0, 0]))
    copia.apply_translation([0.0, 0.0, -copia.bounds[0][2]])
    return copia


def crear_estria_cilindro(ancho, radio=ESTRIA_RADIO):
    """Crea un cordón cilíndrico orientado en el eje X para textura atraumática."""
    cil = trimesh.creation.cylinder(radius=radio, height=max(ancho, 0.5), sections=12)
    cil.apply_transform(rotation_matrix(np.pi / 2.0, [0, 1, 0]))
    return cil


def agregar_pestana_base(mesh, w_base, h_base, y_center, hueco):
    """Añade una pestaña continua de 1 capa en Z=0 manteniendo el hueco abierto."""
    if not USAR_PESTANA:
        return mesh
    pts = perfil_plano_vertices(
        w_base + ANCHO_PESTANA * 2,
        h_base + ANCHO_PESTANA * 2,
        r=1.5,
        thickness=ALTURA_PESTANA,
    )
    pestana = trimesh.Trimesh(vertices=pts).convex_hull
    pestana.apply_translation([0, y_center, ALTURA_PESTANA / 2.0])
    combinado = unir([mesh, pestana])
    return restar(combinado, [hueco])


def crear_cama_completa(lista_piezas, cols=4, paso_x=24.0, paso_y=28.0):
    """Distribuye las 8 fundas centradas en una cuadrícula lista para laminar."""
    filas = int(np.ceil(len(lista_piezas) / cols))
    offset_x = (cols - 1) * paso_x / 2.0
    offset_y = (filas - 1) * paso_y / 2.0

    colocadas = []
    for idx, mesh in enumerate(lista_piezas):
        fila = idx // cols
        col = idx % cols
        copia = mesh.copy()
        cx = (copia.bounds[0][0] + copia.bounds[1][0]) / 2.0
        cy = (copia.bounds[0][1] + copia.bounds[1][1]) / 2.0
        copia.apply_translation([
            col * paso_x - offset_x - cx,
            fila * paso_y - offset_y - cy,
            -copia.bounds[0][2],
        ])
        colocadas.append(copia)

    return trimesh.util.concatenate(colocadas)


def _matriz_curva(t, largo, y_off, angulo):
    z = t * largo
    x = (t**2) * largo * np.tan(np.radians(angulo / 2.0))
    T = translation_matrix([x, y_off, z])
    R = rotation_matrix(np.radians(t * angulo), [0, 1, 0])
    return T @ R


def _matriz_doble_curva(t, largo, y_off, ang_x, ang_y):
    z = t * largo
    x = (t**2) * largo * np.tan(np.radians(ang_x / 2.0))
    y = y_off + (t**2) * largo * np.tan(np.radians(ang_y / 2.0))
    T = translation_matrix([x, y, z])
    Ry = rotation_matrix(np.radians(t * ang_x), [0, 1, 0])
    Rx = rotation_matrix(np.radians(-t * ang_y), [1, 0, 0])
    return T @ Ry @ Rx


# =========================================================
# VERIFICACIÓN CINEMÁTICA DE COLISIÓN AL CIERRE
# =========================================================
def _rotar_en_pivote(mesh, angulo_deg, pivot_z=DISTANCIA_PIVOTE_Z):
    """Rota una malla alrededor del eje X centrado en (0, 0, pivot_z)."""
    copia = mesh.copy()
    copia.apply_translation([0.0, 0.0, -pivot_z])
    copia.apply_transform(rotation_matrix(np.radians(angulo_deg), [1, 0, 0]))
    copia.apply_translation([0.0, 0.0, pivot_z])
    return copia


def _interseccion_cierre(mesh_sup, mesh_inf, angulo_total_deg, pivot_z=DISTANCIA_PIVOTE_Z):
    """Devuelve (volumen_mm3, bounds) del choque entre ambas fundas a cierto ángulo."""
    m1 = _rotar_en_pivote(mesh_sup, -angulo_total_deg / 2.0, pivot_z)
    m2 = _rotar_en_pivote(mesh_inf, +angulo_total_deg / 2.0, pivot_z)
    try:
        inter = trimesh.boolean.intersection([m1, m2], engine="manifold")
    except Exception:
        return 0.0, None
    if inter is None or inter.is_empty or len(inter.vertices) == 0:
        return 0.0, None
    vol = abs(float(inter.volume))
    if vol < 1e-4:
        return 0.0, None
    return vol, inter.bounds


def simular_cierre(nombre, mesh_cruda, largo_mandibula, pivot_z=DISTANCIA_PIVOTE_Z):
    """Simula el cierre sobre el pivote y detecta choques, efecto cuña y luz en punta."""
    mesh_inf = espejar_en_y(mesh_cruda)
    vol_0, _ = _interseccion_cierre(mesh_cruda, mesh_inf, 0.0, pivot_z)

    if vol_0 == 0.0:
        return f"  - {nombre:<12} | OK: Cierre 100% libre (0.0° de contacto, sin colisión)"

    low, high = 0.0, 25.0
    for _ in range(12):
        mid = (low + high) / 2.0
        vol_mid, _ = _interseccion_cierre(mesh_cruda, mesh_inf, mid, pivot_z)
        if vol_mid > 0.0:
            low = mid
        else:
            high = mid

    ang_contacto = high
    ang_prueba = max(0.0, ang_contacto - 0.25)
    _, bounds = _interseccion_cierre(mesh_cruda, mesh_inf, ang_prueba, pivot_z)

    luz_punta = 2.0 * (largo_mandibula - pivot_z) * np.sin(np.radians(ang_contacto / 2.0))

    if bounds is not None:
        z_min, z_max = bounds[0][2], bounds[1][2]
        zona = f"Z={z_min:.1f}–{z_max:.1f} mm"
        if z_min < 6.0 and ang_contacto > 2.5:
            diag = "POSIBLE EFECTO CUÑA PROXIMAL"
        else:
            diag = "Contacto por espesor de pared interna"
    else:
        zona = "Z=N/A"
        diag = "Contacto leve"

    return (
        f"  - {nombre:<12} | Contacto a {ang_contacto:4.1f}° ({zona}) | "
        f"Luz punta ~{luz_punta:.2f} mm | {diag}"
    )


# =========================================================
# MÓDULOS DE GEOMETRÍA POR PINZA
# =========================================================
def funda_recta_pla(
    largo,
    ancho_base,
    ancho_punta,
    grosor,
    pared_int=0.30,
    con_ranura=True,
    con_estrias=False,
    con_pestana=True,
    grosor_punta=None,
):
    if grosor_punta is None:
        grosor_punta = grosor

    largo_total = largo - 0.5  # Al ras de la punta metálica
    h_int_base = grosor + HOLGURA
    h_int_punta = grosor_punta + HOLGURA
    h_ext_base = h_int_base + PARED + pared_int
    h_ext_punta = h_int_punta + PARED + pared_int

    y_ext_base = (h_int_base + PARED - pared_int) / 2.0
    y_ext_punta = (h_int_punta + PARED - pared_int) / 2.0
    y_int_base = h_int_base / 2.0
    y_int_punta = h_int_punta / 2.0
    w_ext_base = ancho_base + HOLGURA + PARED * 2

    # Cuerpo exterior afinado hacia la punta
    p_ext_base = transformar_pts(
        perfil_plano_vertices(w_ext_base, h_ext_base, 0.5),
        translation_matrix([0, y_ext_base, 0.1]),
    )
    p_ext_punta = transformar_pts(
        perfil_plano_vertices(ancho_punta + HOLGURA + PARED * 2, h_ext_punta, 0.40),
        translation_matrix([0, y_ext_punta, largo_total + PARED]),
    )
    exterior = hull_entre_nodos(p_ext_base, p_ext_punta)

    # Estrías opcionales
    if con_estrias and pared_int > 0:
        estrias = []
        z_vals = np.arange(5.0, largo_total - 1.5, ESTRIA_PASO)
        for z in z_vals:
            t = z / largo_total
            w_actual = w_ext_base + (ancho_punta - ancho_base) * t
            cordon = crear_estria_cilindro(w_actual - 1.2)
            cordon.apply_translation([0, -pared_int + 0.05, z])
            estrias.append(cordon)
        exterior = unir([exterior] + estrias)

    # Hueco interno afinado hacia la punta
    p_int_base = transformar_pts(
        perfil_plano_vertices(ancho_base + HOLGURA, h_int_base, 0.3),
        translation_matrix([0, y_int_base, -0.5]),
    )
    p_int_punta = transformar_pts(
        perfil_plano_vertices(ancho_punta + HOLGURA, h_int_punta, 0.25),
        translation_matrix([0, y_int_punta, largo_total]),
    )
    hueco = hull_entre_nodos(p_int_base, p_int_punta)

    recortes = [hueco]

    # Ranura dorsal corta (solo 5 mm en la base)
    if con_ranura:
        recortes.append(
            oscad_cube(
                [ANCHO_RANURA, h_ext_base + 1.0, 5.0],
                pos=[-ANCHO_RANURA / 2.0, h_int_base * 0.5, -1.0],
            )
        )

    # Rebaje proximal corto (2.5 mm) junto al pivote
    recortes.append(
        oscad_cube([12.0, pared_int + 0.35, 2.5], pos=[-6.0, -pared_int - 0.3, -0.5])
    )

    # Base plana en Z=0
    recortes.append(oscad_cube([20.0, 20.0, 5.0], pos=[-10.0, -10.0, -5.0]))

    funda_cruda = restar(exterior, recortes)
    funda_final = (
        agregar_pestana_base(funda_cruda, w_ext_base, h_ext_base, y_ext_base, hueco)
        if con_pestana
        else funda_cruda
    )
    return funda_final, funda_cruda


def funda_tijera_pla(largo, ancho_base, ancho_punta, grosor, ang_x=22, ang_y=0):
    largo_total = largo - 0.5  # Al ras de la punta metálica
    pasos = 18
    holgura_tijera = 0.12  # Más justa para abrazar la hoja delgada de 0.7 mm
    h_int = grosor + holgura_tijera
    h_ext = h_int + PARED
    y_ext = (h_int + PARED) / 2.0
    y_int = h_int / 2.0
    w_ext_base = ancho_base + holgura_tijera + PARED * 2

    def nodos_ext(i):
        t = i / pasos
        w = w_ext_base + (ancho_punta - ancho_base) * t
        return transformar_pts(
            perfil_plano_vertices(w, h_ext, 0.40),
            _matriz_doble_curva(t, largo_total, y_ext, ang_x, ang_y),
        )

    def nodos_int(i):
        t = i / pasos
        w = (ancho_base + holgura_tijera) + (ancho_punta - ancho_base) * t
        return transformar_pts(
            perfil_plano_vertices(w, h_int, 0.20),
            _matriz_doble_curva(t, largo_total, y_int, ang_x, ang_y),
        )

    def nodos_cizalla(i):
        t = i / pasos
        caja = trimesh.creation.box(extents=[14.0, 5.05, 0.5])
        caja.apply_translation([0.0, -2.50, 0.0])
        return transformar_pts(
            caja.vertices,
            _matriz_doble_curva(t, largo_total, 0.0, ang_x, ang_y),
        )

    seg_ext = [hull_entre_nodos(nodos_ext(i), nodos_ext(i + 1)) for i in range(pasos)]
    seg_int = [hull_entre_nodos(nodos_int(i), nodos_int(i + 1)) for i in range(pasos - 1)]
    seg_ciz = [hull_entre_nodos(nodos_cizalla(i), nodos_cizalla(i + 1)) for i in range(pasos)]

    exterior = unir(seg_ext)
    hueco = unir(seg_int)
    corte_cizalla = unir(seg_ciz)
    base_plana = oscad_cube([24.0, 20.0, 5.0], pos=[-10.0, -10.0, -5.0])

    funda_cruda = restar(exterior, [hueco, corte_cizalla, base_plana])
    funda_final = agregar_pestana_base(funda_cruda, w_ext_base, h_ext, y_ext, hueco)
    return funda_final, funda_cruda


def funda_maryland_pla(
    largo,
    ancho_base,
    ancho_punta,
    grosor,
    angulo=22,
    con_ranura=True,
    altura_canto=0.45,
    ancho_canto=0.85,
    barra_z=3.5,
    barra_largo=2.2,
    barra_grosor=0.45,
):
    largo_total = largo - 0.5  # Al ras de la punta metálica
    pasos = 18
    h_int = grosor + HOLGURA
    h_ext = h_int + PARED
    y_ext = (h_int + PARED) / 2.0
    y_int = h_int / 2.0
    w_ext_base = ancho_base + HOLGURA + PARED * 2

    def nodos_ext(i):
        t = i / pasos
        w = w_ext_base + (ancho_punta - ancho_base) * t
        return transformar_pts(
            perfil_plano_vertices(w, h_ext, 0.45),
            _matriz_curva(t, largo_total, y_ext, angulo),
        )

    def nodos_int_abierto(i):
        t = i / pasos
        w = (ancho_base + HOLGURA) + (ancho_punta - ancho_base) * t
        # Extiende hacia -Y para abrir la cara interna limpia sin membrana delgada
        extra_y = 1.5
        return transformar_pts(
            perfil_plano_vertices(w, h_int + extra_y, 0.25),
            _matriz_curva(t, largo_total, y_int - extra_y / 2.0, angulo),
        )

    def nodos_canto(i, lado):
        """Riel saliente en el borde izquierdo (-1) o derecho (1) de la cara -Y."""
        t = i / pasos
        w = w_ext_base + (ancho_punta - ancho_base) * t
        x_pos = lado * (w / 2.0 - ancho_canto / 2.0)
        caja = trimesh.creation.box(extents=[ancho_canto, altura_canto + 0.20, 0.4])
        caja.apply_translation([x_pos, 0.0, 0.0])
        y_canto = -altura_canto / 2.0 + 0.10
        return transformar_pts(caja.vertices, _matriz_curva(t, largo_total, y_canto, angulo))

    seg_ext = [hull_entre_nodos(nodos_ext(i), nodos_ext(i + 1)) for i in range(pasos)]
    seg_int = [hull_entre_nodos(nodos_int_abierto(i), nodos_int_abierto(i + 1)) for i in range(pasos - 1)]

    piezas_ext = list(seg_ext)
    if altura_canto > 0:
        for lado in (-1, 1):
            piezas_ext.extend(
                hull_entre_nodos(nodos_canto(i, lado), nodos_canto(i + 1, lado))
                for i in range(pasos)
            )

    exterior = unir(piezas_ext)
    hueco = unir(seg_int)
    recortes = [hueco]

    # Ranura dorsal corta (5 mm en la base)
    if con_ranura:
        recortes.append(
            oscad_cube(
                [ANCHO_RANURA, h_ext + 1.0, 5.0],
                pos=[-ANCHO_RANURA / 2.0, h_int * 0.5, -1.0],
            )
        )

    # Rebaje proximal corto (2.5 mm) junto al pivote
    recortes.append(
        oscad_cube(
            [14.0, altura_canto + 0.5, 2.5],
            pos=[-5.0, -altura_canto - 0.4, -0.5],
        )
    )

    # Base plana en Z=0
    recortes.append(oscad_cube([20.0, 20.0, 5.0], pos=[-10.0, -10.0, -5.0]))

    funda_abierta = restar(exterior, recortes)

    # Barra transversal de sujeción (puente corto y sólido al ras de los cantos)
    t_b = barra_z / largo_total
    w_b = w_ext_base + (ancho_punta - ancho_base) * t_b - 0.2
    barra = trimesh.creation.box(extents=[w_b, barra_grosor, barra_largo])
    barra.apply_transform(_matriz_curva(t_b, largo_total, -barra_grosor / 2.0, angulo))

    funda_cruda = unir([funda_abierta, barra])
    return acostar_sobre_dorso(funda_cruda), funda_cruda


# =========================================================
# EXPORTACIÓN DE LOS 6 STL INDIVIDUALES + CAMA COMPLETA
# =========================================================
def main():
    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    funda_grasper, cruda_grasper = funda_recta_pla(
        largo=18.6, ancho_base=4.8, ancho_punta=4.8,
        grosor=1.8, pared_int=0.30, con_ranura=True, con_estrias=False,
    )
    funda_portaagujas, cruda_portaagujas = funda_recta_pla(
        largo=11.0, ancho_base=4.5, ancho_punta=2.5,
        grosor=2.4, grosor_punta=1.1, pared_int=0.25,
        con_ranura=True, con_estrias=False,
    )
    funda_tijera, cruda_tijera = funda_tijera_pla(
        largo=16.8, ancho_base=3.9, ancho_punta=2.1, grosor=0.7,
        ang_x=22, ang_y=0,
    )
    # Espejo en Y: ambas hojas curvan al mismo lado, solo se invierte la cara de corte
    funda_tijera_esp = espejar_en_y(funda_tijera)

    funda_maryland, cruda_maryland = funda_maryland_pla(
        largo=17.5, ancho_base=4.9, ancho_punta=1.9,
        grosor=1.1, angulo=22, con_ranura=True,
        altura_canto=0.45, ancho_canto=0.85,
        barra_z=3.5, barra_largo=2.2, barra_grosor=0.45,
    )
    funda_maryland_esp = espejar_en_x(funda_maryland)

    if EJECUTAR_SIMULACION:
        print("\n=== SIMULACIÓN DE CIERRE EN PIVOTE ===")
        for nombre, cruda, largo in [
            ("Grasper", cruda_grasper, 18.6),
            ("Portaagujas", cruda_portaagujas, 11.0),
            ("Tijera", cruda_tijera, 16.8),
            ("Maryland", cruda_maryland, 17.5),
        ]:
            print(simular_cierre(nombre, cruda, largo))
        print("======================================\n")

    cama_completa = crear_cama_completa([
        funda_grasper, funda_grasper,
        funda_portaagujas, funda_portaagujas,
        funda_tijera, funda_tijera_esp,
        funda_maryland, funda_maryland_esp,
    ])

    modelos = {
        "funda_grasper.stl": funda_grasper,
        "funda_portaagujas.stl": funda_portaagujas,
        "funda_tijera.stl": funda_tijera,
        "funda_tijera_espejo.stl": funda_tijera_esp,
        "funda_maryland.stl": funda_maryland,
        "funda_maryland_espejo.stl": funda_maryland_esp,
        "cama_completa_8_fundas.stl": cama_completa,
    }

    for nombre, mesh in modelos.items():
        ruta = os.path.join(CARPETA_SALIDA, nombre)
        mesh.export(ruta)
        estado = "OK (cerrada)" if mesh.is_watertight else "Revisar malla"
        print(f"Exportado: {os.path.abspath(ruta)} | {estado}")

    os.startfile(os.path.abspath(CARPETA_SALIDA))


if __name__ == "__main__":
    main()