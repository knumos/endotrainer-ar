"""Ventana nativa OpenGL 3.3 (GLFW + ModernGL) OPCIONAL para presentar el render 3D desde la GPU (1.3.43).

Se activa con `main3d.py --display glfw` o `display.backend: glfw` en config.yaml; el defecto sigue siendo OpenCV.
Si el paquete `glfw` no esta instalado o la ventana no se puede crear, la sesion vuelve a OpenCV con un aviso.

Con esta salida el bucle en vivo no lee cada fotograma de vuelta a la CPU (glReadPixels + flip + cvtColor + imshow):
el postproceso y el HUD (textura RGBA) se dibujan en la GPU.

Lectura bajo demanda (tecla s, grabacion con overlay, tarjeta final): el render se hace en un FBO PROPIO
(PresentTarget) que luego se copia a la pantalla con un blit antes de swap_buffers. Tras swap_buffers el contenido del
back buffer de la ventana es indefinido en OpenGL, asi que NUNCA se lee de la pantalla: se lee del FBO propio, que
conserva el ultimo fotograma presentado.
"""
from collections import deque

import numpy as np


def glfw_available():
    """True si el paquete Python `glfw` esta instalado."""
    try:
        import glfw  # noqa: F401
        return True
    except Exception:  # noqa
        return False


def overlay_layer(draw_fn, w, h):
    """Capa RGBA premultiplicada (h, w, 4) de cualquier funcion de dibujo OpenCV sobre BGR (HUD, panel g, depuracion,
    REC, avisos), SIN reescribir esas funciones: se dibuja sobre un lienzo negro y otro blanco. Para operaciones
    lineales (texto con mascara, addWeighted/convertScaleAbs, rectangulos opacos, copias) negro = a*color y
    blanco - negro = (1 - a)*255, asi que dst = rgb + (1 - a)*escena reproduce draw_fn(escena) (+-1-2 niveles de
    redondeo). draw_fn(img) dibuja en img y puede devolver una imagen nueva (o None).
    Devuelve (rgba, hay_algo); rgba en orden R, G, B, A con fila 0 arriba."""
    import cv2
    b = np.zeros((h, w, 3), np.uint8)
    wt = np.full((h, w, 3), 255, np.uint8)
    r = draw_fn(b); b = b if r is None else r
    r = draw_fn(wt); wt = wt if r is None else r
    trans = cv2.subtract(wt, b)                                   # (1 - a) * 255 por canal
    a = cv2.subtract(np.full((h, w), 255, np.uint8), cv2.cvtColor(trans, cv2.COLOR_BGR2GRAY))
    rgba = cv2.merge([b[..., 2], b[..., 1], b[..., 0], a])
    return rgba, bool(cv2.countNonZero(a))


def composite_premult(scene_bgr, rgba):
    """Referencia CPU de la mezcla de blend_hud (ONE, ONE_MINUS_SRC_ALPHA): para pruebas."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    src = rgba[..., [2, 1, 0]].astype(np.float32)
    return np.clip(src + (1.0 - a) * scene_bgr.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)


class PresentTarget:
    """FBO propio de presentacion (RGBA8 + profundidad) del tamano logico de la sesion.

    begin() -> FBO donde dibujar; present(dst, dst_size, swap) copia (blit) al destino y luego llama swap();
    read_bgr() lee el ultimo fotograma de ESTE FBO (valido antes y despues del swap)."""

    def __init__(self, ctx, w, h):
        self.ctx, self.w, self.h = ctx, int(w), int(h)
        self.rb = ctx.renderbuffer((self.w, self.h), 4)
        self.depth = ctx.depth_renderbuffer((self.w, self.h))
        self.fbo = ctx.framebuffer([self.rb], self.depth)
        self.frames = 0

    def begin(self):
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        return self.fbo

    def present(self, dst, dst_size=None, swap=None, screen_layer=None):
        """Copia el FBO propio al destino (pantalla) escalando si el framebuffer de la ventana es de otro tamano
        (DPI / ventana redimensionada), mezcla encima screen_layer (RGBA premultiplicado: REC, avisos; NO forma
        parte del FBO propio, igual que en OpenCV no forma parte de la captura) y despues hace swap.
        La lectura posterior usa el FBO propio."""
        if dst is not None:
            dw, dh = dst_size if dst_size is not None else (self.w, self.h)
            if (int(dw), int(dh)) == (self.w, self.h):
                self.ctx.copy_framebuffer(dst, self.fbo)
            else:
                self._blit_scaled(dst, int(dw), int(dh))
            if screen_layer is not None:
                self._draw_layer(dst, int(dw), int(dh), screen_layer)
        self.frames += 1
        if swap is not None:
            swap()

    def _blit_scaled(self, dst, dw, dh):
        # ModernGL no expone glBlitFramebuffer con escala: se dibuja un quad con la textura del FBO propio.
        import moderngl
        ctx = self.ctx
        if getattr(self, "_tex", None) is None:
            self._tex = ctx.texture((self.w, self.h), 4)
            self._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tfbo = ctx.framebuffer([self._tex])
            self._prog = ctx.program(
                vertex_shader="#version 330\nin vec2 p; out vec2 uv; void main(){ uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }",
                fragment_shader="#version 330\nuniform sampler2D t; in vec2 uv; out vec4 o; void main(){ o = texture(t, uv); }")
            self._quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
            self._vao = ctx.vertex_array(self._prog, [(self._quad, "2f", "p")])
        ctx.copy_framebuffer(self._tfbo, self.fbo)
        dst.use(); ctx.viewport = (0, 0, dw, dh)
        self._tex.use(0); self._prog["t"].value = 0
        self._vao.render(moderngl.TRIANGLE_STRIP)

    def _draw_layer(self, dst, dw, dh, rgba):
        import moderngl
        ctx = self.ctx
        if getattr(self, "_ltex", None) is None:
            self._ltex = ctx.texture((self.w, self.h), 4)
            self._ltex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._lprog = ctx.program(
                vertex_shader="#version 330\nin vec2 p; out vec2 uv; void main(){ uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); gl_Position = vec4(p, 0.0, 1.0); }",
                fragment_shader="#version 330\nuniform sampler2D t; in vec2 uv; out vec4 o; void main(){ o = texture(t, uv); }")
            self._lquad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
            self._lvao = ctx.vertex_array(self._lprog, [(self._lquad, "2f", "p")])
        self._ltex.write(np.ascontiguousarray(rgba, np.uint8).tobytes())
        dst.use(); ctx.viewport = (0, 0, dw, dh)
        ctx.disable(moderngl.DEPTH_TEST); ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self._ltex.use(0); self._lprog["t"].value = 0
        self._lvao.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND); ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def read_bgr(self):
        """Ultimo fotograma presentado como BGR uint8 (h, w, 3), fila 0 arriba."""
        import cv2
        raw = self.fbo.read(viewport=(0, 0, self.w, self.h), components=3)
        img = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)
        return cv2.cvtColor(cv2.flip(img, 0), cv2.COLOR_RGB2BGR)

    def release(self):
        for nm in ("_lvao", "_lquad", "_lprog", "_ltex", "_vao", "_quad", "_prog", "_tfbo", "_tex", "fbo", "depth", "rb"):
            o = getattr(self, nm, None)
            if o is not None:
                try:
                    o.release()
                except Exception:  # noqa
                    pass
            setattr(self, nm, None)


class GLWindow:
    """Ventana GLFW con contexto OpenGL 3.3 Core compartido con ModernGL; teclado/raton con codigos estilo OpenCV."""

    _ACTIVE_WINDOWS = 0

    def __init__(self, width, height, title="Endotrainer 3D (GPU)", vsync=False):
        import glfw
        import moderngl
        self._glfw = glfw
        self.logical_w, self.logical_h = int(width), int(height)
        self.title, self.vsync = str(title), bool(vsync)
        self._keys = deque(); self._mouse_cb = None; self._closed = False
        self.win = None; self.ctx = None; self.target = None
        if GLWindow._ACTIVE_WINDOWS == 0 and not glfw.init():
            raise RuntimeError("glfw.init() fallo (sin entorno grafico o driver OpenGL)")
        try:
            glfw.default_window_hints()
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
            glfw.window_hint(glfw.DOUBLEBUFFER, glfw.TRUE)
            glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
            self.win = glfw.create_window(self.logical_w, self.logical_h, self.title, None, None)
            if not self.win:
                raise RuntimeError("glfw.create_window() devolvio None (OpenGL 3.3 no disponible)")
            GLWindow._ACTIVE_WINDOWS += 1
            glfw.make_context_current(self.win)
            glfw.swap_interval(1 if self.vsync else 0)
            self.ctx = moderngl.create_context(require=330)
            self.target = PresentTarget(self.ctx, self.logical_w, self.logical_h)
            self._bind_callbacks()
        except Exception:
            self.close()
            raise

    def _bind_callbacks(self):
        glfw = self._glfw

        def on_char(_win, codepoint):
            if 0 <= codepoint < 128:
                self._keys.append(int(codepoint))

        def on_key(_win, key, _scancode, action, _mods):
            if action not in (glfw.PRESS, glfw.REPEAT):
                return
            if key == glfw.KEY_ESCAPE:
                self._keys.append(27)
            elif key == glfw.KEY_BACKSPACE:
                self._keys.append(8)
            elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                self._keys.append(13)

        def _to_logical(xpos, ypos):
            ww, wh = glfw.get_window_size(self.win)
            lx = int(round(xpos * self.logical_w / max(1, ww))); ly = int(round(ypos * self.logical_h / max(1, wh)))
            return max(0, min(self.logical_w - 1, lx)), max(0, min(self.logical_h - 1, ly))

        def on_cursor(_win, xpos, ypos):
            if self._mouse_cb is not None:
                import cv2
                lx, ly = _to_logical(xpos, ypos)
                self._mouse_cb(cv2.EVENT_MOUSEMOVE, lx, ly, 0, None)

        def on_mouse_btn(_win, button, action, _mods):
            if self._mouse_cb is None:
                return
            import cv2
            lx, ly = _to_logical(*glfw.get_cursor_pos(self.win))
            if button == glfw.MOUSE_BUTTON_LEFT:
                ev = cv2.EVENT_LBUTTONDOWN if action == glfw.PRESS else cv2.EVENT_LBUTTONUP
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                ev = cv2.EVENT_RBUTTONDOWN if action == glfw.PRESS else cv2.EVENT_RBUTTONUP
            else:
                return
            self._mouse_cb(ev, lx, ly, 0, None)

        def on_scroll(_win, _xoff, yoff):
            if self._mouse_cb is None or yoff == 0:
                return
            import cv2
            lx, ly = _to_logical(*glfw.get_cursor_pos(self.win))
            self._mouse_cb(cv2.EVENT_MOUSEWHEEL, lx, ly, 120 if yoff > 0 else -120, None)

        glfw.set_char_callback(self.win, on_char)
        glfw.set_key_callback(self.win, on_key)
        glfw.set_cursor_pos_callback(self.win, on_cursor)
        glfw.set_mouse_button_callback(self.win, on_mouse_btn)
        glfw.set_scroll_callback(self.win, on_scroll)

    def set_mouse_callback(self, fn):
        self._mouse_cb = fn

    def poll_events(self):
        if not self._closed:
            self._glfw.poll_events()

    def poll_key(self):
        return self._keys.popleft() if self._keys else -1

    def should_close(self):
        return self._closed or self.win is None or bool(self._glfw.window_should_close(self.win))

    def framebuffer_size(self):
        if self._closed or self.win is None:
            return self.logical_w, self.logical_h
        w, h = self._glfw.get_framebuffer_size(self.win)
        return max(1, int(w)), max(1, int(h))

    def begin_frame(self):
        """FBO propio donde dibujar este fotograma."""
        return self.target.begin()

    def present(self, screen_layer=None):
        """Blit del FBO propio a la pantalla (+ capa de pantalla opcional) + swap_buffers."""
        if self._closed or self.win is None:
            return
        self.target.present(self.ctx.screen, self.framebuffer_size(), lambda: self._glfw.swap_buffers(self.win),
                            screen_layer=screen_layer)

    def read_screen_bgr(self):
        """Ultimo fotograma presentado (desde el FBO propio, no del back buffer): BGR (h, w, 3)."""
        if self._closed or self.target is None:
            return np.zeros((self.logical_h, self.logical_w, 3), np.uint8)
        return self.target.read_bgr()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.target is not None:
            self.target.release(); self.target = None
        if self.ctx is not None:
            try:
                self.ctx.release()
            except Exception:  # noqa
                pass
            self.ctx = None
        if self.win is not None:
            try:
                self._glfw.destroy_window(self.win)
            except Exception:  # noqa
                pass
            self.win = None
            GLWindow._ACTIVE_WINDOWS = max(0, GLWindow._ACTIVE_WINDOWS - 1)
            if GLWindow._ACTIVE_WINDOWS == 0:
                try:
                    self._glfw.terminate()
                except Exception:  # noqa
                    pass
