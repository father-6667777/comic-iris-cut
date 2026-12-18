"""Read-only measurements of the encoded 30 Hz ink cut. Run with python -B.

The camera supplies the intended position and a rough search scale. The pupil
centre and both white corners are estimated from decoded pixels independently.
All frame numbers are zero-based and distances are in decoded video pixels.
"""
import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from motion import camera, START


def pupil(crop, radius):
    # Match the *inner* iris edge. Measuring the centroid of the coloured pixels
    # would track the changing lid opening instead of the black pupil.
    peak = crop.max(axis=2).astype(np.float32)
    colour = peak - crop.min(axis=2)
    signal = np.clip((colour + .45 * peak - 36) / 165, 0, 1)
    theta = np.linspace(-.48, np.pi + .48, 57, dtype=np.float32)
    ct, st = np.cos(theta), np.sin(theta)
    h, w = peak.shape
    cx, cy, r = w / 2, h / 2, radius
    for step, spread, dr in ((.30, 2.45, .40), (.075, .49, .18), (.018, .12, .07)):
        # Mostly lower arc. The upper rim can be completely behind an eyelid.
        limits = np.arange(-round(spread/step), round(spread/step)+1) * step * radius
        xx, yy, rr = np.meshgrid(cx + limits, cy + limits, r + np.linspace(-dr, dr, 9) * radius)
        x, y, ring = [np.float32(q.reshape(-1, 1)) for q in (xx, yy, rr)]
        offset = max(.083 * radius, 1.3) if step < .2 else max(.22 * radius, 1.7)
        def sample(d):
            return cv2.remap(signal, x + (ring+d)*ct, y + (ring+d)*st,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        contrast = sample(offset) - sample(-offset)
        score = np.clip(contrast, -.35, .83).mean(axis=1)
        j = int(np.argmax(score))
        cx, cy, r = float(x[j, 0]), float(y[j, 0]), float(ring[j, 0])
    return cx, cy, r, float(score[j])


def corners(frame, x, y, iris):
    # Use the outer tips of the two largest sclera components. Reject lens
    # highlights and hair by testing image position, colour and area.
    h, w = frame.shape[:2]
    left, right = max(0, int(x-3.7*iris)), min(w, int(x+3.7*iris))
    top, bottom = max(0, int(y-1.65*iris)), min(h, int(y+1.65*iris))
    roi = frame[top:bottom, left:right]
    minimum = roi.min(axis=2)
    whites = (minimum > 150) & (roi.max(axis=2) - minimum < 54)
    _, lab, stats, centers = cv2.connectedComponentsWithStats(np.uint8(whites), 8)
    ends = []
    for direction in (-1, 1):
        distance = direction * (centers[:,0] + left - x) / iris
        ok = ((distance > .7) & (distance < 2.9) &
              (np.abs(centers[:,1]+top-y) < 1.07*iris) &
              (stats[:,cv2.CC_STAT_AREA] > .035*iris**2))
        ok[0] = False
        if not ok.any():
            return np.nan, np.nan
        j = np.argmax(ok * stats[:,cv2.CC_STAT_AREA])
        sx = np.nonzero(lab == j)[1] + left
        ends.append(float(np.percentile(sx, .5 if direction == -1 else 99.5)))
    return tuple(ends)


def measure(frame, n):
    h, w = frame.shape[:2]
    m = camera(n)
    ax, ay = w*m.ax, h*m.ay
    iris = m.span*w*.103
    r = round(w*.072)
    left, top = round(ax)-r, round(ay)-r
    patch = frame[top:top+2*r, left:left+2*r]
    x, y, radius, score = pupil(patch, .34*iris)
    x, y = x+left, y+top
    a, b = corners(frame, x, y, iris)
    relative = (x-(a+b)/2)/(b-a) if b > a else np.nan
    return np.array([x, y, x-ax, y-ay, radius, score, a, b, relative])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--detail', action='store_true', help='Print every measured frame')
    args = parser.parse_args()
    pixels, chroma = {}, {}
    stream = imageio_ffmpeg.read_frames(str(args.path.resolve(strict=True)), pix_fmt='rgb24')
    meta = next(stream)
    w, h = meta['size']
    print(f"{w}x{h}  {meta['fps']:.3f} fps")
    count = 0
    for n, raw in enumerate(stream):
        count += 1
        if not 61 <= n <= 293:
            continue
        frame = np.frombuffer(raw, np.uint8).reshape(h,w,3)
        if 147 <= n <= 156:
            m = camera(n)
            x, y, d = round(w*m.ax), round(h*m.ay), round(.105*w)
            eye = frame[y-d:y+d, x-d:x+d]
            chroma[n] = np.count_nonzero(np.ptp(eye,axis=2) > 66)
        if 148 <= n <= 154:
            continue
        pixels[n] = row = measure(frame, n)
        if args.detail:
            print(f'{n:3} x/y dx/dy radius confidence left/right relative', np.round(row,3))
    if count != 316 or abs(meta['fps']-30) > .01:
        raise SystemExit(f'Unexpected duration: {count} frames at {meta["fps"]} fps')
    print(f'Decoded {count} frames. Measured {len(pixels)}, excluding blink 148-154.')
    values = np.stack(list(pixels.values()))
    distances = np.linalg.norm(values[:,2:4], axis=1)
    print('Anchor error (px) median/p95/max', np.round(np.percentile(distances,[50,95,100]),2))
    cuts = [n for n in START if n in pixels and n-1 in pixels]
    jumps = [np.linalg.norm(pixels[n][0:2]-pixels[n-1][0:2]) for n in cuts]
    print(f'Max open-eye cut displacement {max(jumps):.2f} px at frame {cuts[np.argmax(jumps)]}')
    print('Coloured area (pixels), frames 147-156',list(chroma.values()))
    failures = {n:np.round(row[2:6],2).tolist() for n,row in pixels.items()
                if (row[5] < .20 or np.hypot(*row[2:4]) > max(2.,.006*w)
                    or not np.isfinite(row[8]))}
    print('Frames to inspect [dx,dy,radius,confidence]',failures)
    weak = []
    print('Shot    good samples   relative gaze excursion (px, % of eye width)')
    for start, stop in zip(START,START[1:]+[294]):
        samples = [pixels[n] for n in range(start,stop) if n in pixels and n not in failures]
        if len(samples) < 2:
            weak.append(start)
            continue
        a = np.stack(samples)
        amount = np.ptp(a[:,8])
        spread = amount * np.median(a[:,7] - a[:,6])
        print(f'{start}-{stop-1}   {len(a):2d}             {spread:6.2f}  {100*amount:5.2f}%')
        if amount < .012:
            weak.append(start)
    print('Low or unmeasurable movement, shot starts:',weak)
    if chroma[151] > .12*max(chroma.values()):
        print('Inspect blink: visible iris at 151')
        return 1
    return int(bool(failures or weak))


if __name__ == '__main__':
    raise SystemExit(main())
