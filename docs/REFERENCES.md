# Referencias (todos los valores clinicos/mecanicos son APROXIMADOS; no es para uso clinico)

No se incluye ningun video ni imagen con copyright en el entregable; las referencias solo se consultaron.

## Anatomia pelvica / toracica (revisiones R1 y R2 de EndoIntern)
- Diagnostics 2021, anatomia de la fosa obturatriz y linfadenectomia pelvica — PMC7825766.
- SLS (Society of Laparoscopic & Robotic Surgeons), capitulo 40: linfadenectomia pelvica laparoscopica.
- Rusch VW et al. 2009, mapa ganglionar IASLC (J Thorac Oncol) — estaciones para VATS/uniportal.
- Revision R1 (5 puntos) y R2 (`correcciones_r2.patch`, commit d6aaa39) de EndoIntern.

## Pared intestinal, sutura y fuerzas
- USP <881> / monografia "Absorbable Surgical Suture": traccion minima media sobre nudo, sintetico absorbible 3-0 = 12,3 N, 4-0 = 7,55 N (trungtamthuoc.com/pdf/absorbable-surgical-suture-usp-ttt.pdf).
- USP "Nonabsorbable Surgical Suture" Clase I: 3-0 = 9,41 N, 4-0 = 5,88 N (trungtamthuoc.com/usp-en/nonabsorbable-surgical-suture).
- Rotura medida de lazos anudados 3-0: ~41-63 N (PMC4836043).
- Desgarro de sutura en intestino delgado porcino: Vicryl 3-0 > PDS 3-0; borde/espaciado < ~5 mm reduce la fuerza (doi:10.1142/S0219519413500164; doi:10.1166/jmihi.2011.1030). Los resumenes no dan un valor en N.
- Arrancamiento en submucosa intestinal (SIS) con sutura 1-0: ~12 N (Kubricht et al., J Urol 2001).
- Grosor de pared: delgado ~2 mm, colon ~2,5 mm (valores de ecografia/TC habituales; APROXIMADO).

**Decision (v1.2.0):** desgarro del tejido por punto (`pullthrough_N`) = **4,6 N, VERIFICADO** para intestino delgado humano: 4,62 +/- 1,40 N (803 ensayos en 35 especimenes; sin efecto significativo de material, calibre, orientacion, edad, sexo ni IMC) - *Characterizing the Suture Pullout Force for Human Small Bowel*, J Biomech Eng 2023, doi:10.1115/1.4063951 (PMID 37916891). Normalizado por bocado: 1,78 +/- 0,69 N/mm axial y 2,05 +/- 0,64 N/mm transversal (cadaver, resumen en J Am Coll Surg, doi:10.1097/01.xcs.0000895924.72215.29). Colon y recto reutilizan 4,6 N (APROXIMADO, sin dato humano localizado). `cheese_N` 3 N APROXIMADO. Rotura del hilo = 12,3 N (minimo USP 3-0 absorbible): el tejido cede antes que el hilo.

**Bronquio (uniportal):** sin dato publicado por punto; 8 N APROXIMADO. Referencias de orden de magnitud (construccion completa, fallo por desgarro del punto): anastomosis traqueal humana de cadaver 161,5 N (PDS 3-0) y 179,9 N (Vicryl 3-0), Laryngoscope 2010, doi:10.1002/lary.20908; canina 102,6 N (puntos sueltos) y 135,5 N (continua), Vet Surg 2006, PMID 16635008; con puntos de refuerzo cartilaginosos 297 vs 173 N, PMID 22527049.

## Hito 2 (v1.0.0)
### VATS izquierda (linfadenectomia 4L, 7, 10L)
- Bronquio principal izquierdo: diametro ~11-12 mm, longitud ~48-52 mm (PLoS One, doi:10.1371/journal.pone.0123177; Eur Rev Med Pharmacol Sci, pp. 3351-3357). Pared ~0,8-1,4 mm (Radiopaedia); lobares ~1,5 mm.
- Arteria pulmonar izquierda ~17,6-20 mm (doi:10.2399/ana.20.013; doi:10.1080/02841850701545755).
- Cayado aortico ~26 mm; n. laringeo recurrente izquierdo ~1,75 mm; ligamento arterioso ~16 x 2,8 mm (PMC6682338).
- Estaciones IASLC (Rusch 2009, arriba). Modelo (v1.2.0): el recurrente nace del vago al borde inferior del cayado, pasa caudal y por detras del ligamento arterioso, rodea la concavidad del cayado y asciende por detras de el (surco traqueoesofagico), comprobado con tools/check_anatomy3d.py (holguras >= 0,8 mm). Recorrido clasico segun Gray's Anatomy y Netter; coordenadas APROXIMADO.
### TAMIS (escision local de espesor completo)
- Margen lateral de 1 cm y espesor completo hasta la grasa perirrectal (SAGES TAMIS spotlight; PMC4593921; e-emj 2023.e26).
- Grosor de pared rectal 2,57 mm (2,28-3,55) (doi:10.1159/000544043).
- Margen profundo > 3 mm como objetivo (NCCN recto; PMC10203817).
### VATS uniportal: sleeve bronquial
- Incision unica ~4 cm en el 4.o espacio intercostal, optica en la parte posterior y los instrumentos por debajo (PMC6783705; PMC4775265; Bolufer, vats.amegroups 8717).
- Sutura continua 3-0 PDS/Prolene; se empieza por la pared posterior (membranosa) (EJCTS 56(5):876; JTCVS Techniques 2020).
- Modelo: bronquio E 0,3 MPa APROXIMADO (cartilagos no modelados por separado). Desgarro de pared bronquial 8 N **no verificado**.
### Nudo
- Nudo de cirujano 2-1-1: el primer lazo doble no desliza mientras se hace el segundo; >= 3 lazos se considera seguro (manuales de tecnica quirurgica basica). El modelo es un "cinch" (cierre hasta la tension objetivo, ~1 N APROXIMADO), no una simulacion de la geometria del nudo.


## Puntuación de sesión (v1.1) — APROXIMADO
La puntuación 0-100 (`endotrainer/sim3d/scoring.py`) combina seguridad (60 %) y progreso (40 %) con penalizaciones elegidas por criterio docente, **sin validación publicada**. Inspirada en la lógica de métricas de error/tiempo de simuladores de realidad virtual (p. ej. Seymour NE et al., *Ann Surg* 2002;236:458-464; Grantcharov TP et al., *Br J Surg* 2004;91:146-150), pero los pesos no proceden de esas fuentes. Úsese solo para comparar intentos propios.


## v1.3.0: Ivor Lewis y hemicolectomías D2 (posiciones esquemáticas, APROXIMADO)
- Estaciones ganglionares esofágicas/gástricas (3, 7, 8a, 9, 11p, 107, 108, 110): Japan Esophageal Society. Japanese Classification of Esophageal Cancer, 11th ed. *Esophagus* 2017;14:1-36 y 37-65. AJCC Cancer Staging Manual, 8th ed. (2017), capítulo de esófago.
- Ivor Lewis mínimamente invasiva (fase abdominal + VATS derecha, anastomosis intratorácica): Luketich JD et al. *Ann Surg* 2012;256:95-103.
- D2 = ganglios pericólicos (x1) + intermedios (x2); D3 añade los principales (x3): Japanese Society for Cancer of the Colon and Rectum. JSCCR guidelines 2019. *Int J Clin Oncol* 2020;25:1-42; Japanese Classification of Colorectal, Appendiceal, and Anal Carcinoma, 3rd English ed. *J Anus Rectum Colon* 2019;3:175-195.
- CME/ligadura central (solo como contexto): Hohenberger W et al. *Colorectal Dis* 2009;11:354-364.
- Grosor de la pared esofágica (4 mm) y calibre íleon/colon: APROXIMADO (valores típicos de ecografía/TC; no medidos en tejido para este simulador). Fuerza de desgarro: se reutiliza 4,6 N (intestino delgado), APROXIMADO para esófago y colon.
