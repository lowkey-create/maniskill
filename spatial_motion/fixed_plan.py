"""Enumerate the fixed-start plan and its deterministic replacement candidates."""
from collections import Counter
from itertools import product

import numpy as np
from scipy.spatial.distance import pdist

from .plan import PLANES, build_motion, motions

FIXED_START = (0.505, 0.0, 0.260)
QUOTAS = {"train": 5069, "validation": 563, "test": 1364}
DEVELOPMENT_COUNTS = dict(line=704, circle=440, arc=528, line_line=1232,
                          line_circle=1232, zigzag_circle=968, helix=528)
TEST_COUNTS = dict(line=44, circle=44, arc=132, line_line=264, line_circle=352,
                   zigzag_circle=264, helix=88, circle_line=176)
CARDINAL = (0, 90, 180, 270)
DIAGONAL = (45, 135, 225, 315)
SIGNS = (-1, 1)
FACES = ("same", "cross")
TURNS = (45, 90, 135)


def grid(kind, **params):
    for plane, values in product(PLANES, product(*params.values())):
        yield build_motion(kind, plane, dict(zip(params, values)))


def additions():
    yield from grid("line", length_cm=(10, 15, 20), heading_deg=DIAGONAL)
    yield from grid("line", length_cm=(13, 18), heading_deg=CARDINAL)
    yield from grid("line", length_cm=(11, 14, 16, 19), heading_deg=CARDINAL + DIAGONAL)
    yield from grid("circle", diameter_cm=(10, 15, 20), rotation=SIGNS, radial_deg=(180, 270))
    yield from grid("circle", diameter_cm=(13, 17), rotation=SIGNS, radial_deg=CARDINAL)
    yield from grid("arc", diameter_cm=(16, 20), rotation=SIGNS, radial_deg=(0, 90),
                    sweep_deg=(100, 150, 165))
    yield from grid("line_line", length_cm=(13,), heading_deg=(45, 225), second_length_cm=(6,),
                    turn_deg=(45, 135), turn_sign=SIGNS, face=FACES)
    yield from grid("line_line", length_cm=(13,), heading_deg=(0, 90), second_length_cm=(4, 5),
                    turn_deg=TURNS, turn_sign=SIGNS, face=FACES)
    yield from grid("line_circle", length_cm=(13,), heading_deg=CARDINAL, face=FACES,
                    diameter_cm=(6,), rotation=SIGNS, radial_deg=(90,))
    yield from grid("line_circle", length_cm=(10, 13), heading_deg=CARDINAL, face=FACES,
                    diameter_cm=(5,), rotation=SIGNS, radial_deg=(0,))
    for length, turns in ((4, (45, 135)), (5, TURNS)):
        yield from grid("zigzag_circle", length_cm=(10,), heading_deg=(0,), second_length_cm=(length,),
                        turn_deg=turns, turn_sign=SIGNS, face=FACES, diameter_cm=(4,),
                        rotation=SIGNS, radial_deg=(0,))
    yield from grid("helix", diameter_cm=(10, 16), rotation=SIGNS, turns=(1, 2),
                    rise_cm=(5, 6, 7), radial_deg=(0,))
    yield from grid("helix", diameter_cm=(10, 16), rotation=SIGNS, turns=(1, 2),
                    rise_cm=(6,), radial_deg=(90,))


def reserves(test):
    extra_headings = tuple(22.5 + 45 * index for index in range(8))
    if test:
        yield from grid("line", length_cm=(12,), heading_deg=DIAGONAL + extra_headings)
        yield from grid("circle", diameter_cm=(12,), rotation=SIGNS, radial_deg=(180, 270, 45, 135))
        yield from grid("arc", diameter_cm=(18,), rotation=SIGNS, radial_deg=(0, 90),
                        sweep_deg=(100, 150, 165))
        yield from grid("line_line", length_cm=(12,), second_length_cm=(6,), heading_deg=DIAGONAL,
                        turn_deg=TURNS, turn_sign=SIGNS, face=FACES)
        yield from grid("line_circle", length_cm=(12,), heading_deg=DIAGONAL, face=FACES,
                        diameter_cm=(4, 6), rotation=SIGNS, radial_deg=(0,))
        yield from grid("zigzag_circle", length_cm=(12,), heading_deg=(45, 225), second_length_cm=(3,),
                        turn_deg=TURNS, turn_sign=SIGNS, face=FACES,
                        diameter_cm=(4,), rotation=SIGNS, radial_deg=(0,))
        yield from grid("helix", diameter_cm=(12,), rotation=SIGNS, turns=(1, 2),
                        rise_cm=(4, 8), radial_deg=(90,))
        yield from grid("circle_line", diameter_cm=(10, 14), rotation=SIGNS, length_cm=(6, 8),
                        heading_deg=(90, 270), face=("same",), radial_deg=(90,))
    else:
        yield from grid("line", length_cm=(10, 13, 15, 17, 19, 20), heading_deg=extra_headings)
        yield from grid("circle", diameter_cm=(11, 16, 19), rotation=SIGNS, radial_deg=CARDINAL)
        yield from grid("arc", diameter_cm=(16, 20), rotation=SIGNS, radial_deg=(180, 270),
                        sweep_deg=(90, 120, 150, 180))
        yield from grid("line_line", length_cm=(10,), heading_deg=DIAGONAL, second_length_cm=(6,),
                        turn_deg=TURNS, turn_sign=SIGNS, face=FACES)
        yield from grid("line_line", length_cm=(13,), heading_deg=(135, 315), second_length_cm=(6,),
                        turn_deg=TURNS, turn_sign=SIGNS, face=FACES)
        yield from grid("line_circle", length_cm=(10, 13), heading_deg=DIAGONAL, face=FACES,
                        diameter_cm=(4, 6), rotation=SIGNS, radial_deg=(0,))
        yield from grid("zigzag_circle", length_cm=(10,), heading_deg=(45, 225), second_length_cm=(3,),
                        turn_deg=TURNS, turn_sign=SIGNS, face=FACES,
                        diameter_cm=(4,), rotation=SIGNS, radial_deg=(0,))
        yield from grid("helix", diameter_cm=(10, 16), rotation=SIGNS, turns=(1, 2),
                        rise_cm=(4, 5, 7, 8), radial_deg=(90,))


def path_key(motion):
    return np.rint(motion.path.astype(np.float64) * 1e6).astype(np.int32).tobytes()


def make_pools():
    seen = set()
    pools = {}
    summary = {}
    for name, source in (
        ("test", motions("test")),
        ("development", (*motions("train"), *additions())),
        ("test_reserve", reserves(True)),
        ("development_reserve", reserves(False)),
    ):
        selected = []
        counts = Counter()
        for motion in source:
            counts["candidates"] += 1
            key = path_key(motion)
            if key in seen:
                counts["duplicate"] += 1
                continue
            span = pdist(motion.path).max()
            if not 0.09995 <= span <= 0.2000001:
                counts["outside_span"] += 1
                continue
            seen.add(key)
            selected.append(motion)
        pools[name] = selected
        summary[name] = dict(counts, eligible=len(selected), by_kind=dict(Counter(m.kind for m in selected)))
    return pools, summary
