"""Construye web/index.html (autocontenido) a partir de web/src/* y shared/endotrainer_data.json.
Uso:  python tools/build_web.py         (escribe web/index.html)
      python tools/build_web.py --check (sale con 1 si web/index.html no esta al dia)"""
import html as html_lib
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "web", "src")
OUT = os.path.join(ROOT, "web", "index.html")
DATA = os.path.join(ROOT, "shared", "endotrainer_data.json")


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def embedded_json(data):
    """JSON compacto y seguro dentro de <script> (sin '</')."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True).replace("</", "<\\/")


def build():
    data = json.loads(read(DATA))
    html = read(os.path.join(SRC, "template.html"))
    for key, val in (("VERSION", html_lib.escape(str(data["version"]), quote=True)), ("CSS", read(os.path.join(SRC, "style.css"))),
                     ("CORE", read(os.path.join(SRC, "core.js"))),
                     ("CONTENT", read(os.path.join(SRC, "content.js"))),
                     ("THREE", read(os.path.join(ROOT, "web", "vendor", "three.min.js")).replace("</script", "<\\/script")),
                     ("SIM3D", read(os.path.join(SRC, "sim3d.js"))), ("VIEW3D", read(os.path.join(SRC, "view3d.js"))), ("APP", read(os.path.join(SRC, "app.js"))),
                     ("DATA", embedded_json(data))):
        html = html.replace("{{" + key + "}}", val)
    return html


def main():
    html = build()
    if "--check" in sys.argv:
        ok = os.path.exists(OUT) and read(OUT) == html
        print("web/index.html al dia" if ok else "web/index.html DESACTUALIZADO: ejecuta python tools/build_web.py")
        sys.exit(0 if ok else 1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("OK", OUT, f"{len(html) // 1024} KB")


if __name__ == "__main__":
    main()
