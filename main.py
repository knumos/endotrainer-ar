#!/usr/bin/env python3
"""Entrada de la version modular: python main.py [--camera N] [--test] [--render-all DIR] [--config config.yaml]"""
import argparse, sys
import yaml
from endotrainer.core.app import run, render_all

ap = argparse.ArgumentParser(description="Endotrainer AR")
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--camera", type=int)
ap.add_argument("--test", action="store_true")
ap.add_argument("--render-all", metavar="DIR")
a = ap.parse_args()
from endotrainer.localcfg import load_config   # crea config.yaml desde la plantilla si falta
cfg = load_config(a.config)

if a.render_all:
    c = cfg.get("camera", {}); render_all(a.render_all, c.get("width", 1280), c.get("height", 720), cfg); sys.exit(0)
run(cfg, a.camera, a.test)
