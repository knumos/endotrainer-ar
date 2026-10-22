"""Primitivas de dibujo compartidas."""
import cv2
import numpy as np

ALPHA = 0.45
C_GUIDE = (0, 255, 255)
C_SAFE = (0, 200, 0)
C_DANGER = (0, 0, 255)
C_INFO = (255, 200, 0)
C_WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def P(w, h, fx, fy):
    return int(w * fx), int(h * fy)


def label(img, text, org, color=C_WHITE, scale=0.5, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def blend(frame, layer, alpha=ALPHA):
    mask = layer.any(axis=2)
    out = frame.copy()
    out[mask] = cv2.addWeighted(frame, 1 - alpha, layer, alpha, 0)[mask]
    return out


def set_alpha(a):
    global ALPHA
    ALPHA = a
