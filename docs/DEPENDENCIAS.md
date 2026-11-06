# Dependencias y trazabilidad

## Estado del endurecimiento
Los rangos de `requirements.txt` y `requirements-3d.txt` no son un lock. No se fijan versiones nuevas sin probar Windows/Python 3.10–3.12 y el motor GPU. Los paquetes disponibles en el entorno Linux de pruebas no verifican esa compatibilidad.

`run3d_windows.bat` elimina variantes OpenCV que comparten `cv2` antes de reinstalar **desde el archivo de requisitos completo**, incluido el reintento. Se retiraron la actualizacion abierta de pip y la reinstalacion posterior de OpenCV desde un requisito independiente. El archivo de requisitos sigue conteniendo rangos: esto evita ignorar futuros pines/locks pero no hace reproducible aun toda la instalacion. Si se adopta un lock, el instalador debe apuntar a ese archivo verificado.

Siguiente paso: resolver y probar por plataforma/arquitectura/Python admitido, registrar versiones y hashes de ruedas y dependencias transitivas, ejecutar las pruebas y documentar la actualizacion. No hay una auditoria CVE completada ni una afirmacion de ausencia de vulnerabilidades.

## Inventario del vendor ya incluido
- Archivo: `web/vendor/three.min.js`.
- Version declarada en el bundle: revision **149** de Three.js (r149).
- Licencia: **MIT**, `web/vendor/three.LICENSE`; copyright 2010–2023 three.js authors. Conservarla al distribuir.
- SHA-256 del archivo incluido: `8a5f7249903b54d30f79f708699d2fed2d6a1d0741a4cd41377d1f01bb5a2271`.
- El hash identifica el artefacto local: no acredita por si solo su origen ni que este actualizado. No se descargo ni reemplazo el vendor en este trabajo.

## Herramientas de capturas
`tools/chromium_options.js` activa explicitamente el sandbox de Playwright/Chromium. Las excepciones `ENDOTRAINER_CHROMIUM_NO_SANDBOX=1` y `ENDOTRAINER_ALLOW_UNSAFE_SWIFTSHADER=1` son independientes, solo para ejecucion aislada sin datos privados. No se iniciaron esas herramientas durante el endurecimiento.
