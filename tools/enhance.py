"""Brighten, denoise, colour-balance and compress the photos for the web.

Usage: python tools/enhance.py <folder with 1.jpg..20.jpg> photos
Needs: pip install opencv-python-headless numpy
Only light, colour, noise and sharpness change. Faces are not altered.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

WIDTH = 800
# number: (name, crop as x0,y0,x1,y1 fractions, target brightness, denoise)
PHOTOS = {
    1: ("blur", None, 125, 6), 2: ("wave", None, 135, 3),
    3: ("shy", None, 135, 2), 4: ("stairs", None, 135, 4),
    5: ("retro", None, 130, 0), 6: ("bus", (.26, .1, 1, .84), 130, 2),
    7: ("cheek", None, 135, 2), 8: ("bite", None, 122, 2),
    9: ("movie", None, 95, 4), 10: ("lookaway", None, 120, 2),
    11: ("sleepy", None, 118, 5), 12: ("train", None, 132, 3),
    13: ("close", None, 138, 3), 14: ("saree-gaze", None, 145, 0),
    15: ("saree", None, 140, 0), 16: ("hijab", None, 138, 2),
    17: ("cuddle", None, 138, 5), 18: ("kiss", None, 145, 0),
    19: ("foreheads", None, 128, 4), 20: ("cafe", None, 105, 3),
}

def enhance(job):
    src, dst, crop, target, noise = job
    im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    if crop:
        h, w = im.shape[:2]
        x0, y0, x1, y1 = crop
        im = im[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
    h, w = im.shape[:2]
    if w > WIDTH:
        im = cv2.resize(im, (WIDTH, round(h*WIDTH/w)), interpolation=cv2.INTER_AREA)
    if noise:
        im = cv2.fastNlMeansDenoisingColored(im, None, noise, noise + 2, 5, 15)
    # gentle grey-world white balance (10%)
    f = im.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    f *= 1 + .1*(m.mean()/m - 1)
    im = np.clip(f, 0, 255).astype(np.uint8)
    L, a, b = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2LAB))
    # haze removal, then brightness via gamma, then soft local contrast
    lo, hi = np.percentile(L, (.5, 99.7))
    l = np.clip((L.astype(np.float32) - lo*.8)/(hi - lo*.8), 0, 1)
    gamma = np.clip(np.log(target/255)/np.log(max(l.mean(), .02)), .6, 1.1)
    l = (l**gamma*255).astype(np.uint8)
    l = cv2.addWeighted(l, .82, cv2.createCLAHE(1.6, (6, 6)).apply(l), .18, 0)
    l = cv2.addWeighted(l, 1.25, cv2.GaussianBlur(l, (0, 0), 1.6), -.25, 0)
    a, b = (np.clip((c.astype(np.float32)-128)*1.03+128, 0, 255).astype(np.uint8) for c in (a, b))
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    cv2.imencode(".webp", out, [cv2.IMWRITE_WEBP_QUALITY, 72])[1].tofile(dst)
    return f"{Path(dst).name} {out.shape[1]}x{out.shape[0]} {Path(dst).stat().st_size//1024}KB"

if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    jobs = [(str(src/f"{n}.jpg"), str(dst/f"{name}.webp"), c, t, d)
            for n, (name, c, t, d) in PHOTOS.items()]
    with ProcessPoolExecutor(6) as pool:
        print(*pool.map(enhance, jobs), sep="\n")
