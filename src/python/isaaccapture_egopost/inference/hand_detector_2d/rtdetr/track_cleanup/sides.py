# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""``sides_per_tracklet``: assign one hand side per tracklet by lifetime voting.

Links boxes chosen by ``selection.select_position`` into side-agnostic tracklets
and votes each tracklet's side from two-hand x-ordering and single-hand image
half; frames with weak per-frame evidence follow their tracklet's side.
"""

from __future__ import annotations

import math
from typing import Any

from .motion import side_of


def link_tracklets(
    items_by_t: list[list[dict[str, Any]]],
    N: int,
    cfg: Any,
    fps: float,
) -> list[dict[str, Any]]:
    """Link per-frame box dicts into constant-velocity tracklets, setting ``item['tl']``."""
    max_gap = max(1, round(cfg.tracklet_gap_s * fps))
    tracks: list[dict[str, Any]] = []
    alive_ids: list[int] = []
    for t in range(N):
        items = items_by_t[t]
        if not items:
            continue
        still_alive: list[int] = []
        for k in alive_ids:
            tr = tracks[k]
            if tr["alive"] and t - tr["last_t"] <= max_gap:
                still_alive.append(k)
            else:
                tr["alive"] = False
        alive_ids = still_alive
        act = alive_ids
        D = {}
        for i, it in enumerate(items):
            b = it["box"]
            for k in act:
                tr = tracks[k]
                dt = t - tr["last_t"]
                px, py = tr["box"][0] + tr["v"][0] * dt, tr["box"][1] + tr["v"][1] * dt
                s = max(side_of(b), side_of(tr["box"]))
                d = math.hypot(b[0] - px, b[1] - py) / s
                if (
                    d <= cfg.tracklet_dist
                    and abs(math.log(side_of(b) / side_of(tr["box"])))
                    <= cfg.tracklet_size
                ):
                    D[(i, k)] = d
        amb_i, amb_k = set(), set()
        for i in range(len(items)):
            ds = sorted(d for (ii, k), d in D.items() if ii == i)
            if len(ds) >= 2 and ds[1] - ds[0] < cfg.tracklet_ambiguity:
                amb_i.add(i)
        for k in act:
            ds = sorted(d for (i, kk), d in D.items() if kk == k)
            if len(ds) >= 2 and ds[1] - ds[0] < cfg.tracklet_ambiguity:
                amb_k.add(k)
        cand = [(i, k) for (i, k) in D if i not in amb_i and k not in amb_k]
        best, best_key = {}, None

        def search(idx, used_k, cur, cost, items=items, cand=cand, D=D):
            nonlocal best, best_key
            if idx == len(items):
                key = (-len(cur), cost)
                if best_key is None or key < best_key:
                    best_key, best = key, dict(cur)
                return
            search(idx + 1, used_k, cur, cost)
            for i, k in cand:
                if i == idx and k not in used_k:
                    cur[i] = k
                    search(idx + 1, used_k | {k}, cur, cost + D[(i, k)])
                    del cur[i]

        search(0, frozenset(), {}, 0.0)
        if amb_k:
            for k in amb_k:
                tracks[k]["alive"] = False
            alive_ids = [k for k in alive_ids if k not in amb_k]
        for i, it in enumerate(items):
            b = it["box"]
            if i in best:
                k = best[i]
                tr = tracks[k]
                dt = t - tr["last_t"]
                tr["v"] = ((b[0] - tr["box"][0]) / dt, (b[1] - tr["box"][1]) / dt)
                tr["box"], tr["last_t"] = b, t
                tr["items"].append(it)
                it["tl"] = k
            else:
                new_id = len(tracks)
                tracks.append(
                    {
                        "alive": True,
                        "last_t": t,
                        "box": b,
                        "v": (0.0, 0.0),
                        "items": [it],
                    }
                )
                alive_ids.append(new_id)
                it["tl"] = new_id
    return tracks


def relabel(
    sel: dict[str, dict[str, list]],
    cfg: Any,
    W: int,
    fps: float,
) -> tuple[dict[str, dict[str, list]], dict[str, int]]:
    """sel: select_position output {'L'/'R': {'present', 'box', 'score', 'src'}} -> (new
    sel, same format; stats)."""
    N = len(sel["L"]["present"])
    items_by_t = [[] for _ in range(N)]
    for s in ("L", "R"):
        o = sel[s]
        for t in range(N):
            if o["present"][t]:
                items_by_t[t].append(
                    {
                        "t": t,
                        "side0": s,
                        "box": list(o["box"][t]),
                        "score": o["score"][t],
                        "src": o["src"][t],
                    }
                )
    tracks = link_tracklets(items_by_t, N, cfg, fps)
    sep = cfg.tracklet_sep_hi > cfg.tracklet_sep_lo
    for tr in tracks:
        e = 0.0
        for it in tr["items"]:
            t, b = it["t"], it["box"]
            others = [x for x in items_by_t[t] if x is not it]
            if others:
                ob = others[0]["box"]
                w = 1.0
                if sep:
                    r = abs(b[0] - ob[0]) / (0.5 * (side_of(b) + side_of(ob)))
                    w = max(
                        0.0,
                        min(
                            1.0,
                            (r - cfg.tracklet_sep_lo)
                            / (cfg.tracklet_sep_hi - cfg.tracklet_sep_lo),
                        ),
                    )
                v = w * (1.0 if b[0] > ob[0] else -1.0)
                it["strength"] = w
            else:
                v = max(-1.0, min(1.0, (b[0] - W / 2) / (cfg.tracklet_band * W)))
                it["strength"] = abs(v)
            e += v
        tr["vote"] = e
        tr["frames"] = {it["t"] for it in tr["items"]}
    order = sorted(range(len(tracks)), key=lambda k: -abs(tracks[k]["vote"]))
    side_at = [dict() for _ in range(N)]
    stats = {
        "tracklets": len(tracks),
        "flipped_frames": 0,
        "collisions": 0,
        "kept_frame_sides": 0,
    }
    for k in order:
        tr = tracks[k]
        want = "R" if tr["vote"] > 0 else "L"
        if any(want in side_at[t] for t in tr["frames"]):
            stats["collisions"] += 1
            other = "L" if want == "R" else "R"
            if any(other in side_at[t] for t in tr["frames"]):
                # both sides taken on some shared frame: keep the per-frame sides
                tr["side"] = None
                continue
            want = other
        tr["side"] = want
        for t in tr["frames"]:
            side_at[t][want] = k
    out = {
        s: {
            "present": [False] * N,
            "box": [[0.0] * 4 for _ in range(N)],
            "score": [0.0] * N,
            "src": [0] * N,
        }
        for s in ("L", "R")
    }
    for t in range(N):
        its = items_by_t[t]
        sides = [
            it["side0"]
            if (cfg.tracklet_weak_only > 0 and it["strength"] >= cfg.tracklet_weak_only)
            else (tracks[it["tl"]]["side"] or it["side0"])
            for it in its
        ]
        if len(its) == 2 and sides[0] == sides[1]:
            sides = [it["side0"] for it in its]
            stats["kept_frame_sides"] += 1
        for it, s in zip(its, sides):
            if s != it["side0"]:
                stats["flipped_frames"] += 1
            o = out[s]
            o["present"][t] = True
            o["box"][t] = list(it["box"])
            o["score"][t] = it["score"]
            o["src"][t] = it["src"]
    return out, stats
