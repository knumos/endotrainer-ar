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


## v1.3.0: Ivor Lewis y hemicolectomías D2 (posiciones esquemáticas, APROXIMADO). Referencias verificadas en línea el 30/10/2026 (v1.3.1)
- Estaciones esofágicas y abdominales: Japan Esophageal Society. Japanese Classification of Esophageal Cancer, 11th Edition: part I. *Esophagus* 2017;14:1-36. doi:10.1007/s10388-016-0551-7 (acceso abierto, PMC5222932). Part II and III: *Esophagus* 2017;14:37-65. doi:10.1007/s10388-016-0556-2. VERIFICADO: 107 = subcarínicos, 108 = paraesofágicos torácicos medios, 110 = paraesofágicos torácicos inferiores, 7 = a. gástrica izquierda, 8a = a. hepática común (grupo anterosuperior), 9 = tronco celíaco, 11p = a. esplénica proximal. En la 11ª ed. la estación 3 se divide en 3a (ramas de la gástrica izquierda) y 3b (ramas de la gástrica derecha); el modelo usa 3a (corregido en v1.3.1).
- Rice TW, Kelsen D, Blackstone EH, et al. Esophagus and Esophagogastric Junction. En: Amin MB, et al. (eds.). *AJCC Cancer Staging Manual*, 8th ed. Springer; 2017:185-202. doi:10.1007/978-3-319-40618-3_16. Solo como contexto (estadificación); no se usa ningún valor numérico.
- Ivor Lewis mínimamente invasiva: Luketich JD, Pennathur A, Awais O, et al. Outcomes after minimally invasive esophagectomy: review of over 1000 patients. *Ann Surg* 2012;256(1):95-103. doi:10.1097/SLA.0b013e3182590603. VERIFICADO: laparoscopia + VATS con anastomosis torácica (MIE-chest), con menos lesiones del recurrente que la anastomosis cervical.
- D2 colónica: Japanese Society for Cancer of the Colon and Rectum. Japanese Classification of Colorectal, Appendiceal, and Anal Carcinoma: the 3d English Edition [Secondary Publication]. *J Anus Rectum Colon* 2019;3(4):175-195. doi:10.23922/jarc.2019-018. VERIFICADO: D2 = disección completa de los ganglios pericólicos e intermedios; D3 añade los principales. Pericólicos: 201, 211, 221, 231, 241. Intermedios: 202 (ileocólicos), 212 (cólica derecha), 222-rt/222-lt (cólica media), 232 (cólica izquierda), 242 (sigmoideos) y 252 (tronco de la AMI). Principales: 203, 213, 223, 253. El modelo usa 222-rt (corregido en v1.3.1). La izquierda no incluye 252 (simplificación; ver pendientes).
- Hashiguchi Y, Muro K, Saito Y, et al. Japanese Society for Cancer of the Colon and Rectum (JSCCR) guidelines 2019 for the treatment of colorectal cancer. *Int J Clin Oncol* 2020;25(1):1-42. doi:10.1007/s10147-019-01485-z.
- CME/ligadura central (solo como contexto): Hohenberger W, Weber K, Matzel K, Papadopoulos T, Merkel S. Standardized surgery for colonic cancer: complete mesocolic excision and central ligation - technical notes and outcome. *Colorectal Dis* 2009;11(4):354-364. doi:10.1111/j.1463-1318.2008.01735.x. VERIFICADO.
- NO VERIFICADO / APROXIMADO: grosor de la pared esofágica (4 mm) y calibre del íleon y del colon (valores típicos, no tomados de una fuente concreta). Fuerza de desgarro: se reutiliza 4,6 N (medida en intestino delgado) para esófago y colon. Posiciones 3D de todas las estaciones: esquemáticas.

## Tracking: filtro One-Euro opcional (v1.3.1)
- Casiez G, Roussel N, Vogel D. 1€ filter: a simple speed-based low-pass filter for noisy input in interactive systems. *Proc. CHI 2012*:2527-2530. doi:10.1145/2207676.2208639. VERIFICADO. Se activa con `tracking.one_euro` en `config.yaml` y está desactivado por defecto (EMA). Los parámetros min_cutoff 1,0, beta 0,02 y d_cutoff 1,0 son APROXIMADOS y no proceden del artículo; hay que calibrarlos con la cámara real.

## Revisión anatómica R3 (v1.3.1). Fuentes comprobadas en línea
- Cirocchi R et al. Arterias del colon derecho: metaanálisis de variantes de las ramas de la AMS (41 estudios, n = 4691). *Colorectal Dis* 2021. doi:10.1111/codi.15861. VERIFICADO: cólica derecha presente en el 72,6 % (IC95 61,3-82,5 %); ileocólica retro-VMS en el 55,1 % (anterior en el 44,5 %); cólica derecha anterior a la VMS en el 87,3 %.
- Negoi I, Beuran M, Hostiuc S, Negoi RI, Inoue Y. Surgical anatomy of the superior mesenteric vessels related to colon and pancreatic surgery: a systematic review and meta-analysis. *Sci Rep* 2018;8:4184 (publicado el 8 de marzo de 2018; 45 estudios, 6090 especímenes). doi:10.1038/s41598-018-22641-x. VERIFICADO (autores incluidos): ileocólica posterior a la VMS en el 57,4 %, cólica derecha presente en el 60,1 % (anterior a la VMS en el 89,4 %) y tronco de Henle en el 89,7 %.
- Haywood M, Molyneux C, Mahadevan V, Srinivasaiah N. Right colic artery anatomy: a systematic review of cadaveric studies. *Tech Coloproctol* 2017;21(12):937-943. doi:10.1007/s10151-017-1717-6 (PMC5719130). VERIFICADO (texto completo en Europe PMC): la cólica derecha nace de la AMS en el 36,8 %, de la ileocólica en el 31,9 % y de la raíz de la cólica media en el 27,7 %; está ausente en el 8,9 %. Ojo: los porcentajes de "presencia" dependen de la definición, y por eso las cifras varían entre el 60 y el 91 %.
- Alsabilah J, Kim WR, Kim NK. Vascular structures of the right colon. *Scand J Surg* 2016. doi:10.1177/1457496916650999. Citado en Negoi 2018; no he abierto el texto.
- Conducto torácico: StatPearls "Anatomy, Thorax, Thoracic Duct" (NBK513227, PMID 30020599) y Radiopaedia. VERIFICADO (texto de la fuente leído a través del buscador; la NCBI bloquea la descarga directa): asciende entre la aorta y la ácigos, pasa por detrás del esófago a la altura de T7 y cruza a la izquierda hacia T5 (rango T4-T6 según Radiopaedia).
- Gonadales que cruzan por delante del uréter: StatPearls "Anatomy, Abdomen and Pelvis, Ureter" (NBK532980, PMID 30422575). VERIFICADO: "the gonadal vessels pass anterior to the ureter a third of the way to the bladder". Además: 8a anterosuperior y 3a/3b (JES 11.ª ed., verificada arriba), D2/D3 y la estación 252 (JSCCR, verificada arriba).

## Revisión anatómica R4 (v1.3.3). Fuentes comprobadas en línea el 31/10/2026
- Vago derecho: pasa por detrás del hilio pulmonar derecho, se distribuye sobre el esófago (plexo esofágico) y forma sobre todo el tronco vagal posterior. Fuente: anatomy.co.uk, "Course of Vagus Nerve" (https://anatomy.co.uk/course-of-vagus-nerve), página leída. El modelo lleva el vago dcho. a la cara posterolateral derecha del esófago por debajo del hilio.
- Cayado de la ácigos: pasa por detrás del hilio derecho, arquea por encima y drena en la vena cava superior. Fuente: StatPearls "Anatomy, Thorax, Azygos Veins" (PMID 32119317), resumen leído en Europe PMC. Se añade la V. cava superior; su calibre (Ø16 mm) es APROXIMADO y no procede de una fuente concreta.
- Calibre aórtico: Rogers IS et al., Framingham Heart Study (Am J Cardiol 2013; PMID 23497775, PMC3644324), resumen leído en Europe PMC. Aorta torácica descendente de 25,8 mm en hombres y 23,1 mm en mujeres. El modelo pasa de 18 a 23 mm.
- Aorta a la altura del tronco celíaco: ~23 mm en hombres y ~20 mm en mujeres (Thoracic Key, "Thoracoabdominal Aneurysms", https://thoracickey.com/thoracoabdominal-aneurysms/, capítulo de libro leído). El modelo pasa de 12 a 20 mm. Hay normas poblacionales por regiones en el estudio de Copenhague (doi:10.1093/ehjci/jez012), pero no he podido leer su tabla de valores.
- Tronco gastrocólico de Henle: Negoi 2018 (*Sci Rep*, doi:10.1038/s41598-018-22641-x), texto completo leído. Está presente en el 89,7 %, mide de media 3,9 mm de diámetro y 14,2 mm de longitud, y drena en la cara anterior derecha de la VMS, entre el borde inferior del páncreas y 20 mm por debajo. Stefura T et al., Clin Anat 2018;31:1109-1121 (doi:10.1002/ca.23228), resumen leído: prevalencia del 86,9 % y Ø 4,2 mm.
- Anastomosis ileocólica: Choy PY et al., Cochrane 2011 (PMID 21901690), resumen leído en PubMed. La anastomosis mecánica término-terminal funcional tiene menos fugas que la manual. El modo del simulador sigue siendo un ejercicio de sutura manual.
- Comprobación de la integración (31/10/2026): PMID 23497775 (Rogers 2013, Am J Cardiol 111:1510-6: DTA 25,8/23,1 mm) y PMID 21901690 (Choy 2011, Cochrane CD004320: OR de fuga 0,48) VERIFICADOS en PubMed. Negoi 2018 (Henle 89,7 %, 3,9 mm, 14,2 mm, 7,5 mm bajo el páncreas) VERIFICADO en nature.com. El Clin Anat 2018 es de Stefura et al., no de Negoi. La estructura se llama 'Tronco de Henle' porque Negoi considera el gastrocólico un subtipo. Thoracic Key (aorta celíaca) y anatomy.co.uk: fuentes secundarias, NO VERIFICADAS. El calibre de la VCS es APROXIMADO.

## Revisión anatómica R5 (v1.3.4). Fuentes comprobadas en línea el 31/10/2026
- Niveles de linfadenectomía (Querleu D, Morrow CP. Classification of radical hysterectomy. Lancet Oncol 2008;9:297-303; PMID 18308255, doi:10.1016/S1470-2045(08)70074-3): resumen leído en PubMed; definición de niveles leída en el manual KGOG que la adopta (PMC5165073). Nivel 1 ilíaca externa e interna (con obturatriz), nivel 2 ilíaca común (con presacros), nivel 3 paraórtico inframesentérico y nivel 4 paraórtico infrarrenal; límites en la bifurcación ilíaca, la bifurcación aórtica y la AMI. El campo 2D (pared pélvica derecha) no llega a la aorta: la zona craneal pasa a llamarse «Interilíaca».
- Tronco celíaco: StatPearls 'Anatomy, Abdomen and Pelvis: Celiac Trunk' (NBK459241), leído: 1,5-2 cm. Gray's Anatomy (20.ª ed., texto de dominio público reproducido en IMAIOS): ~1,25 cm. Serie de 45 cadáveres (doi:10.18231/2394-2126.2018.0026): media 1,5 cm (0,3-2,7). El modelo pasa de ~6 a ~12 mm.
- Vena cava superior: Mahlon MA, Yoon HC. J Vasc Interv Radiol 2007;18:1106-10 (PMID 17804772), resumen leído: longitud 70,7 ± 14,1 mm; borde superior 30,4 mm por encima de la carina; unión cavoatrial 40,3 mm por debajo. Lin FY et al. Acad Radiol 2009;16:981-7 (PMID 19394871), resumen leído: área p5-p95 1,08-4,42 cm². El Ø 2,1 ± 0,7 cm atribuido a Mahlon solo lo he visto citado en una revisión (PMC10439982), NO en el resumen. StatPearls 'Superior Vena Cava' (NBK545255), leído: a la altura del cayado de la ácigos atraviesa el pericardio fibroso. El modelo pasa de Ø16 a Ø20 mm y llega a 30 mm bajo la carina.
- Esófago sin serosa (adventicia): NCI SEER Training, 'Anatomy of the Esophagus' (https://training.seer.cancer.gov/ugi/anatomy/esophagus.html), leído. El aviso de la aguja usa ahora la superficie de cada modo (`anastomosis.entry_surface`).

## Revisión anatómica R6 (v1.3.6). Fuentes comprobadas en línea el 31/10/2026
- Recurrente izquierdo: Gray's Anatomy (20.ª ed., 1918; texto de dominio público reproducido en IMAIOS, 'Left recurrent laryngeal nerve'), leído: nace a la izquierda del cayado y lo rodea por debajo en el punto donde se inserta el ligamento arterioso. Se corrigen el paso 2 del modo 2D VATS («rodea el ligamento arterioso») y la pista 3 del VATS 3D.
- Bronquios principales: Gray's Anatomy (20.ª ed.; texto reproducido en UNSW Embryology, 'File:Gray0961.jpg'), leído: el derecho es más ancho, más corto (~2,5 cm) y más vertical; el izquierdo es de menor calibre y mide ~5 cm. Pirinç B et al. Anatomy 2020;14(1):22-28 (doi:10.2399/ana.20.013), resumen leído: 200 TC sanas, bronquio principal derecho 17,3 ± 3,5 mm, izquierdo 16,6 ± 5,5 mm, AP izquierda 18,1 ± 4,3 mm. El bronquio principal derecho de Ivor Lewis torácico pasa de Ø12 a Ø14 mm.
- Tráquea: Breatnach E et al. AJR 1984;142:903-6 (PMID 6609569), resumen leído: diámetro coronal normal 13-25 mm en hombres y 10-21 mm en mujeres. Ø16 del modelo, sin cambio.
- Cayado aórtico (VATS, Ø24 mm, sin cambio): Hager A et al. J Thorac Cardiovasc Surg 2002;123:1060-6 (PMID 12063451), resumen leído: arco transverso distal 2,61 ± 0,41 cm, istmo 2,47 ± 0,40 cm.
- AP izquierda (VATS, Ø18 mm, sin cambio): Bozlar U et al. Acta Radiol 2007;48:1086-91 (PMID 17963079), resumen leído: límite superior normal 22,1 mm; media 18,1 mm según Pirinç 2020. Nevsky G et al. AJR 2011;196:788-94 (PMID 21427326): en el resumen, solo los valores normalizados (1,0-1,1 cm/m²).

## Revisión anatómica R7 (v1.3.7)
- Pericardio: extremo craneal 3 mm más caudal y todo él 2 mm más lateral; el bronquio principal dcho. queda a +1,8 mm del pericardio y se mantiene el contacto con la VCS. Ganglio 107: r de 4 a 3,5 mm (+0,8 mm del bronquio dcho.). APROXIMADO.
- Citas corregidas: Negoi 2018 = *Sci Rep* 8:4184, doi:10.1038/s41598-018-22641-x. El reparto 55,1 / 44,5 % de R3 es de Cirocchi et al., *Colorectal Dis* 2021, doi:10.1111/codi.15861. Haywood = *Tech Coloproctol* 2017 (no 2016), doi:10.1007/s10151-017-1717-6.
