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

**Decision:** desgarro del tejido (`pullthrough_N`) = 6 N, APROXIMADO y **no verificado numericamente** (no hay dato publicado directo para 3-0/4-0 en asa delgada humana); rotura del hilo = 12,3 N (minimo USP 3-0 absorbible), de modo que el tejido cede antes que el hilo, como en la practica.
