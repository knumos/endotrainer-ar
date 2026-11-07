"""Regresión didáctica R12: cierre TAMIS y estaciones VATS."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from endotrainer.overlays.tamis import Tamis

ROOT = Path(__file__).resolve().parents[1]

class Canvas:
    def __init__(self):
        self.lines = []
    def ref_ellipse(self, *a): pass
    def pt(self, x, y): return (x, y)
    def polyline(self, pts, color, width, closed=False): self.lines.append((pts, closed))
    def circle(self, *a): pass

class R12Anatomia(unittest.TestCase):
    def test_cierre_transversal_python(self):
        c = Canvas(); Tamis().draw(c, 3)
        pts, closed = c.lines[0]
        self.assertFalse(closed)
        self.assertEqual(len(set(p[1] for p in pts)), 1)
        self.assertGreater(len(set(p[0] for p in pts)), 2)

    def test_no_sutura_antes_de_reseccion(self):
        for step in range(3):
            c = Canvas(); Tamis().draw(c, step)
            self.assertFalse(c.lines)

    def test_textos_sin_estaciones_fusionadas_ni_zona_fantasma(self):
        d = json.loads((ROOT/'shared/endotrainer_data.json').read_text())
        t = d['sim3d_gpu']['procedures']['tamis']
        self.assertEqual(t['structures'], [])
        self.assertIn('fuera del campo 3D', t['hints'][3])
        self.assertNotIn('(zona roja)', t['hints'][3])
        modes = {m['key']: m for m in d['modes']}
        self.assertIn('transversal', modes['tamis']['steps'][3])
        self.assertIn('medial', modes['vats']['steps'][1])
        self.assertIn('lateral', modes['vats']['steps'][1])
        self.assertIn('no se modela', modes['vats']['steps'][3])

    @unittest.skipUnless(shutil.which('node'), 'node no instalado')
    def test_cierre_transversal_web_ejecutado(self):
        js = r'''
const fs=require('fs'), assert=require('assert');
const s=fs.readFileSync(process.argv[1],'utf8');
const body=s.match(/    3\(cv, m, step\) \{([\s\S]*?)\n    \},\n    5\(/)[1];
const f=new Function('cv','m','step',body);
for(let step=0;step<4;step++) {
 let lines=[];
 const cv={T:{pt:(x,y)=>[x,y]},refEllipse(){},circle(){},polyline:(p,c,w,closed)=>lines.push([p,closed])};
 f(cv,{},step);
 if(step<3) assert.equal(lines.length,0);
 else { assert.equal(lines.length,1); assert.equal(lines[0][1],false); assert.equal(new Set(lines[0][0].map(p=>p[1])).size,1); assert.equal(lines[0][0].length,8); }
}
'''
        subprocess.run(['node','-e',js,str(ROOT/'web/src/app.js')],check=True,capture_output=True,text=True)
