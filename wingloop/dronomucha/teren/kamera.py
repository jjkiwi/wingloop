"""The thermal camera looking down, and the laser rangefinder beside it.

A pixel of a camera 60 m up covers a quarter of a metre of ground, of one
100 m up with a 32 x 24 array, three metres: what it reads is the
temperature of everything in that patch, mixed. So each pixel's patch of
ground is found -- where its corners' rays meet the slope -- and where an
object lies in it, the patch is sampled finely and the object's warm parts
mixed in with the ground's in the share of the patch they cover -- as the
camera sees them along its rays: someone standing at a picture's edge is
seen from the side, not from above. A person
lying on snow fills a 0.25 m pixel and is 15 K warm in it; in a 2 m pixel
they are 2 K warm, as warm as a sunlit stone. Then the optics' blur and the
sensor's noise.

The camera sits on a two-axis gimbal: it looks ``pochylenie`` degrees below
the horizon (90: straight down) along the heading, however the platform
leans. The rangefinder looks along the camera's middle; it reaches as far
as its model does in daylight (:data:`DALMIERZE`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..platformy import Kamera
from . import obiekty as O
from . import teren as T

#: Rangefinders: how far each reaches outdoors over rock and snow, m, and its noise.
DALMIERZE = {"TF02-Pro": (13.5, 0.01), "TF03-100": (50.0, 0.01), "TF03-180": (100.0, 0.01)}


@dataclass
class Widok:
    """One picture: the temperatures (rows, columns), C; where each pixel's middle meets the
    ground (rows, columns, 3); how much ground a pixel covers there, m; where
    from (x, y, z) and which way (heading, radians)."""

    temp: np.ndarray
    ziemia: np.ndarray
    gsd: np.ndarray
    skad: np.ndarray
    kurs: float
    rogi: np.ndarray  # the picture's four corners on the ground, (4, 3)


def promienie(kamera: Kamera, kurs: float, pochylenie: float = 90.0, krawedzie=False):
    """The camera's rays in the world: (rows, columns, 3), or at the pixels' corners."""
    w, h = kamera.px
    tw = np.tan(np.deg2rad(kamera.fov) / 2)
    th = tw * h / w
    n = (w + 1, h + 1) if krawedzie else (w, h)
    if krawedzie:
        tx, ty = np.linspace(tw, -tw, n[0]), np.linspace(th, -th, n[1])
    else:
        half_x, half_y = tw * (1 - 1 / w), th * (1 - 1 / h)
        tx, ty = np.linspace(half_x, -half_x, n[0]), np.linspace(half_y, -half_y, n[1])
    el = -np.deg2rad(pochylenie)
    b = np.array([np.cos(kurs) * np.cos(el), np.sin(kurs) * np.cos(el), np.sin(el)])
    left = np.array([-np.sin(kurs), np.cos(kurs), 0.0])
    up = np.cross(b, left)
    TX, TY = np.meshgrid(tx, ty)
    d = b + TX[..., None] * left + TY[..., None] * up
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _wewnatrz(obj: O.Obiekt, px, py, skad=None):
    """Which points of the ground (x, y) the object hides from a camera at ``skad`` (x, y,
    z), and the temperature seen there -- its topmost part's -- or NaN.

    A part ``h`` m above the ground is seen against the ground further from
    the camera than it stands, by ``h / (H - h)`` of how far it is from the
    point under the camera (``H``: the camera's height over the object's
    ground): someone standing straight below is a head and shoulders, 20 m
    to the side a body lying outward. Each capsule's two ends and each
    ellipsoid's middle are moved so. ``skad`` None: seen from straight above.

    A part the sun warms (``slonce``) is warmer where its surface faces the
    sun more than its top does, cooler where less (:mod:`.obiekty`): the
    surface is taken where the part is seen, its slope from the part's shape.
    """
    c, s = np.cos(obj.yaw), np.sin(obj.yaw)
    lx = c * (px - obj.x) + s * (py - obj.y)
    ly = -s * (px - obj.x) + c * (py - obj.y)
    if skad is not None:
        height = float(skad[2]) - obj.z
        cam = (
            c * (skad[0] - obj.x) + s * (skad[1] - obj.y),
            -s * (skad[0] - obj.x) + c * (skad[1] - obj.y),
        )

    def seen(q):
        """Where on the ground a point of a part is seen."""
        if skad is None:
            return q[0], q[1]
        k = q[2] / max(height - q[2], 0.5)
        return q[0] + (q[0] - cam[0]) * k, q[1] + (q[1] - cam[1]) * k

    sun = None
    if obj.slonce is not None:
        sx, sy, sz = obj.slonce
        sun = (c * sx + s * sy, -s * sx + c * sy, sz)
    temp = np.full(px.shape, np.nan)
    top = np.full(px.shape, -np.inf)
    for part in obj.czesci:
        if part.pod_sniegiem:
            continue
        if part.typ == "kapsula":
            (ax, ay), (bx, by) = seen(part.a), seen(part.b)
            abx, aby = bx - ax, by - ay
            f = np.clip(
                ((lx - ax) * abx + (ly - ay) * aby) / max(abx * abx + aby * aby, 1e-9), 0, 1
            )
            dx, dy = lx - ax - f * abx, ly - ay - f * aby
            inside = np.hypot(dx, dy) < part.r
            z = max(part.a[2], part.b[2]) + part.r
            nx, ny = dx / part.r, dy / part.r
            nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        else:
            (cx, cy), cz, (rx, ry, rz) = seen(part.a), part.a[2], part.r
            u, v = (lx - cx) / rx, (ly - cy) / ry
            inside = u * u + v * v < 1.0
            z = cz + rz
            nx, ny = u / rx, v / ry
            nz = np.sqrt(np.clip(1.0 - u * u - v * v, 0.0, 1.0)) / rz
            norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            nx, ny, nz = nx / norm, ny / norm, nz / norm
        win = inside & (z > top)
        if sun is not None and part.slonce:
            light = np.maximum(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0)
            temp[win] = part.temp + part.slonce * (light[win] - max(sun[2], 0.0))
        else:
            temp[win] = part.temp
        top[win] = z
    return temp


def zdjecie(
    t: T.Teren,
    ground_temp: np.ndarray,
    obiekty: list,
    kamera: Kamera,
    skad,
    kurs: float,
    pochylenie: float = 90.0,
    rng=None,
    rozmycie: float = 0.5,
) -> Widok:
    """A picture from ``skad`` (x, y, z), heading ``kurs`` radians, the camera
    ``pochylenie`` degrees below the horizon."""
    from scipy.ndimage import gaussian_filter

    skad = np.asarray(skad, dtype=float)
    corners = t.trafienie(skad, promienie(kamera, kurs, pochylenie, krawedzie=True))
    mid = 0.25 * (corners[:-1, :-1] + corners[1:, :-1] + corners[:-1, 1:] + corners[1:, 1:])
    span_x = np.linalg.norm(corners[:-1, 1:] - corners[:-1, :-1], axis=-1)
    span_y = np.linalg.norm(corners[1:, :-1] - corners[:-1, :-1], axis=-1)
    gsd = np.sqrt(span_x * span_y)
    temp = t.pole(ground_temp, mid[..., 0], mid[..., 1])
    for obj in obiekty:
        # Seen from the side, a tall object reaches further over the ground. One
        # level with the camera or above it is not seen from above at all; one
        # more than 45 degrees off straight down is in no picture of a camera
        # looking down.
        tall, up = obj.wysokosc(), skad[2] - obj.z
        away = float(np.hypot(skad[0] - obj.x, skad[1] - obj.y))
        if up < tall + 1.0 or (pochylenie > 80.0 and away > up):
            continue
        far = obj.zasieg() + away * tall / (up - tall) + 1.5 * gsd
        near = np.hypot(mid[..., 0] - obj.x, mid[..., 1] - obj.y) < far
        if not near.any():
            continue
        rows, cols = np.nonzero(near)
        k = int(np.clip(np.ceil(gsd[rows, cols].max() / 0.08), 3, 12))
        f = (np.arange(k) + 0.5) / k
        fu, fv = np.meshgrid(f, f)
        c00 = corners[rows, cols][:, None, None, :]
        c01 = corners[rows, cols + 1][:, None, None, :]
        c10 = corners[rows + 1, cols][:, None, None, :]
        c11 = corners[rows + 1, cols + 1][:, None, None, :]
        u, v = fu[None, ..., None], fv[None, ..., None]
        sub = (1 - u) * (1 - v) * c00 + u * (1 - v) * c01 + (1 - u) * v * c10 + u * v * c11
        part_t = _wewnatrz(obj, sub[..., 0], sub[..., 1], skad)
        base = temp[rows, cols][:, None, None]
        mixed = np.where(np.isnan(part_t), base, part_t).mean(axis=(1, 2))
        temp[rows, cols] = mixed
    if rozmycie:
        temp = gaussian_filter(temp, rozmycie)
    rng = rng if rng is not None else np.random.default_rng()
    temp = temp + kamera.netd * rng.standard_normal(temp.shape)
    rogi = corners[[0, 0, -1, -1], [0, -1, -1, 0]]
    return Widok(temp, mid, gsd, skad, kurs, rogi)


def dalmierz(t: T.Teren, skad, kierunek, model: str = "TF03-180", rng=None):
    """How far the beam along ``kierunek`` goes to the ground, m, or None beyond its reach;
    and where it hits."""
    zasieg, szum = DALMIERZE[model]
    hit = t.trafienie(np.asarray(skad, float), np.asarray(kierunek, float)[None])[0]
    d = float(np.linalg.norm(hit - skad))
    rng = rng if rng is not None else np.random.default_rng()
    if d > zasieg:
        return None, hit
    return d * (1 + szum * rng.standard_normal()), hit
