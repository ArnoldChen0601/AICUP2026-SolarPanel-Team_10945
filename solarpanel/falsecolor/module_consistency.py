"""Makes ``hotspot`` flags consistent across the views of each physical module in the pseudo-colour IR frames.

A module is a clean track of ``common_tracks.fc_tracks`` for R1-R3, or an identity group of ``module_identity`` for
the minority rule and the completion.
"""
from __future__ import annotations

import collections
import itertools
from collections import Counter
from pathlib import Path
from typing import Any

from solarpanel.common import tracks as common_tracks
from solarpanel.falsecolor import heat_patterns, module_identity


# Rules on a clean track of n views, kf flagged after the small-spot step and kwd withdrawn by it: R1 restores the
# withdrawn views, R2 withdraws small-spot tracks' flags, R3 reverts square-mark flags, R4 withdraws minority flags.
RESTORE_TYPES = ('SQ', 'BAND', 'MULTI', 'SPOTmed')   # R1: modal types that allow the restore
RESTORE_MIN_REST, RESTORE_FRAC = 2, (2, 3)           # R1: n - kwd >= 2 and kf / (n - kwd) >= 2/3
WITHDRAW_SMALL_FRAC = (1, 2)                         # R2, on tracks of modal type SPOTsmall: kwd >= n / 2
REVERT_MIN_N, REVERT_SQ_FRAC = 5, (1, 5)             # R3: n >= 5 and at most n / 5 views of type SQ
MINORITY_FRAC = (1, 3)                               # R4 (tracks, identity groups): withdraw if 1 <= flagged <= n / 3
VOID_MIN_LINKS = 5

RULES = ('R1', 'R2', 'R3', 'R4')
MIN_VIEWS = 4
FRACTION = (4, 3)         # completion: flagged share k / n >= 3 / 4, as FRACTION[0] * k >= FRACTION[1] * n

Submission = dict[str, list[dict[str, Any]]]
View, Pair = module_identity.View, module_identity.Pair


def modal_type(kinds: list[str]) -> str:
    count = Counter(kinds)
    return min(count, key=lambda t: (-count[t], heat_patterns.TYPES.index(t)))


def view_types(view, built: Submission, clean) -> dict[tuple[str, int], str]:
    """Heat-pattern type of every view of the clean tracks, keyed by (frame id, object index)."""
    need = {v for t in clean for v in t}
    out: dict[tuple[str, int], str] = {}
    for key, idx, objects in heat_patterns.pseudo_colour_frames(Path(view), built, labels=('hotspot', 'solar_panel')):
        frame = Path(key).stem.split('_')[-1]
        for i, o in enumerate(objects):
            if (frame, i) in need:
                kind = heat_patterns.module_type(idx, o['points'])
                out[(frame, i)] = kind
    return out


def decide(
    clean, key_of: dict[str, str], types: dict[tuple[str, int], str],
    unmarked: Submission, marked: Submission, trimmed: Submission
) -> tuple[dict[str, list[tuple[int, dict]]], dict[str, Any]]:
    """Per rule R1-R3, the new objects as ((key, object index), object) pairs; and a report."""
    hits: dict[str, list[tuple[tuple[str, int], dict]]] = {'R1': [], 'R2': [], 'R3': []}
    units: dict[str, int] = {'R1': 0, 'R2': 0, 'R3': 0}
    for track in clean:
        views = [(key_of[f], int(i)) for f, i in track]
        n = len(views)
        kinds = [types[(f, i)] for f, i in track]
        modal = modal_type(kinds)
        withdrawn = [v for v in views
                     if marked[v[0]][v[1]]['label'] == 'hotspot' and trimmed[v[0]][v[1]]['label'] == 'solar_panel']
        flagged = [v for v in views if trimmed[v[0]][v[1]]['label'] == 'hotspot']
        mark_added = [v for v in views
                      if unmarked[v[0]][v[1]]['label'] == 'solar_panel' and marked[v[0]][v[1]]['label'] == 'hotspot']
        kwd, kf = len(withdrawn), len(flagged)
        rest = n - kwd
        if (withdrawn and modal in RESTORE_TYPES and rest >= RESTORE_MIN_REST
                and kf * RESTORE_FRAC[1] >= RESTORE_FRAC[0] * rest):
            hits['R1'] += [(v, marked[v[0]][v[1]]) for v in withdrawn]
            units['R1'] += 1
        if flagged and modal == 'SPOTsmall' and kwd * WITHDRAW_SMALL_FRAC[1] >= WITHDRAW_SMALL_FRAC[0] * n:
            hits['R2'] += [(v, dict(label='solar_panel', points=trimmed[v[0]][v[1]]['points']))
                           for v in flagged]
            units['R2'] += 1
        if mark_added and n >= REVERT_MIN_N and kinds.count('SQ') * REVERT_SQ_FRAC[1] <= REVERT_SQ_FRAC[0] * n:
            back = [v for v in mark_added if trimmed[v[0]][v[1]]['label'] == 'hotspot']
            if back:
                hits['R3'] += [(v, unmarked[v[0]][v[1]]) for v in back]
                units['R3'] += 1
    seen = Counter(v for rule in hits.values() for v, _ in rule)
    report = dict(units=units, views={r: len(h) for r, h in hits.items()},
                  overlapping_views=sorted(f'{k}:{i}' for (k, i), c in seen.items() if c > 1))
    return hits, report


def withdraw_minority(
    clean, key_of: dict[str, str], current: Submission
) -> tuple[list[tuple[tuple[str, int], dict]], int]:
    """R4 on clean tracks: ((key, object index), withdrawn object) pairs, and the number of minority-flagged tracks."""
    hits: list[tuple[tuple[str, int], dict]] = []
    units = 0
    for track in clean:
        views = [(key_of[f], int(i)) for f, i in track]
        flagged = [v for v in views if current[v[0]][v[1]]['label'] == 'hotspot']
        if flagged and len(flagged) * MINORITY_FRAC[1] <= MINORITY_FRAC[0] * len(views):
            hits += [(v, dict(label='solar_panel', points=current[v[0]][v[1]]['points'])) for v in flagged]
            units += 1
    return hits, units


def site_withdrawals(
    groups, key_of: dict[str, str], current: Submission
) -> tuple[dict[tuple[str, int], dict], dict[str, int]]:
    """Objects of all views of ``groups`` by (key, object index) after R4 on every group, usable or not; and counts."""
    result: dict[tuple[str, int], dict] = {}
    count = dict(groups=0, views=0, groups_withdrawn=0, withdrawn=0)
    for g in groups:
        views = [(key_of[f], int(i)) for f, i in g]
        flagged = [v for v in views if current[v[0]][v[1]]['label'] == 'hotspot']
        withdraw = bool(flagged) and len(flagged) * MINORITY_FRAC[1] <= MINORITY_FRAC[0] * len(views)
        count['groups'] += 1
        count['views'] += len(views)
        count['groups_withdrawn'] += withdraw
        for v in views:
            if withdraw and v in flagged:
                result[v] = dict(label='solar_panel', points=current[v[0]][v[1]]['points'])
                count['withdrawn'] += 1
            else:
                result[v] = current[v[0]][v[1]]
    return result, count


def full_minority(groups: list[list[View]], pre: set[View], now: set[View]) -> set[View]:
    """``hotspot`` views after R4 on the usable groups, read on ``pre``; the views of other groups keep ``now``."""
    out: set[View] = set()
    for g in groups:
        if module_identity.usable(g):
            kf = sum(v in pre for v in g)
            if not (kf >= 1 and kf * MINORITY_FRAC[1] <= MINORITY_FRAC[0] * len(g)):
                out.update(v for v in g if v in pre)
        else:
            out.update(v for v in g if v in now)
    return out


def contradicted_pairs(groups: list[list[View]], tracks: list[list[View]]) -> tuple[set[Pair], dict[View, list[Pair]]]:
    """Contradicted frame pairs, and the frame pairs of the track links of each view."""
    gid_of = {v: n for n, g in enumerate(groups) for v in g}
    members = [dict(g) for g in groups]            # frame -> object index; a conflicting group keeps its last view
    direct: collections.Counter = collections.Counter()
    agree: collections.Counter = collections.Counter()
    links: dict[View, list[Pair]] = collections.defaultdict(list)
    for t in tracks:
        if len(t) < 2:
            continue
        for (a, i), (b, j) in itertools.combinations(sorted(t), 2):
            if (a, i) not in gid_of or (b, j) not in gid_of:
                continue
            p = (a, b)
            ga, gb = gid_of[(a, i)], gid_of[(b, j)]
            if ga == gb:
                agree[p] += 1
            elif (b in members[ga] and members[ga][b] != j) or (a in members[gb] and members[gb][a] != i):
                direct[p] += 1
            links[(a, i)].append(p)
            links[(b, j)].append(p)
    bad = {p for p in direct if direct[p] >= VOID_MIN_LINKS and agree[p] == 0}
    return bad, links


def void_withdrawals(groups: list[list[View]], tracks: list[list[View]], pre: set[View], now: set[View]) -> set[View]:
    """Views outside usable groups withdrawn by R4 (in ``pre``, not ``now``) with links, all on contradicted pairs."""
    bad, links = contradicted_pairs(groups, tracks)
    free = {v for g in groups if not module_identity.usable(g) for v in g}
    return {v for v in free if v in pre and v not in now and links.get(v) and all(p in bad for p in links[v])}


def identity_changes(
    view: Path, before: dict[str, list[dict[str, Any]]], after: dict[str, list[dict[str, Any]]],
    components: list[set[str]], tracks: list[list[View]], key_of: dict[str, str]
) -> tuple[list[tuple[tuple[str, int], dict]], dict[str, Any]]:
    """Changes to ``after`` (``before`` after R4 on the clean tracks) that apply R4 per identity group, and a report."""
    hot = lambda s, v: s[key_of[v[0]]][v[1]]['label'] == 'hotspot'
    changes: list[tuple[tuple[str, int], dict]] = []
    rep = dict(components=0, groups=0, usable_groups=0, conflicting_groups=0, restored=0, withdrawn=0, void=0,
               full_groups_withdrawn=0, fallback_views=0)
    for comp in components:
        if len(comp) < 2:
            continue
        groups = module_identity.component_identity(view, before, sorted(comp), key_of)
        views = [v for g in groups for v in g]
        pre = {v for v in views if hot(before, v)}
        now = {v for v in views if hot(after, v)}
        full = full_minority(groups, pre, now)
        void = void_withdrawals(groups, tracks, pre, now)
        new = full | void
        rep['components'] += 1
        rep['groups'] += len(groups)
        rep['usable_groups'] += sum(module_identity.usable(g) for g in groups)
        rep['conflicting_groups'] += sum(module_identity.conflicting(g) for g in groups)
        for v in sorted(views):
            if (v in new) == (v in now):
                continue
            key = key_of[v[0]]
            if v in new:
                changes.append(((key, v[1]), before[key][v[1]]))
                rep['restored'] += 1
            else:
                changes.append(((key, v[1]), dict(label='solar_panel', points=after[key][v[1]]['points'])))
                rep['withdrawn'] += 1
        rep['void'] += len(void)
        rep['fallback_views'] += sum(len(g) for g in groups if not module_identity.usable(g))
        rep['full_groups_withdrawn'] += sum(
            1 for g in groups
            if module_identity.usable(g) and (kf := sum(v in pre for v in g)) >= 1
            and kf * MINORITY_FRAC[1] <= MINORITY_FRAC[0] * len(g))
    return changes, rep


def apply_coherence(
    view, unmarked: Submission, marked: Submission, trimmed: Submission, site_inputs
) -> tuple[Submission, dict[str, Any]]:
    """Apply R1-R3 per clean track to ``trimmed``, then R4 per site identity group; returns (new submission, report).

    ``unmarked``, ``marked`` and ``trimmed`` are the submission before the square-mark step, after it and after the
    small-spot withdrawal; ``site_inputs`` is (student probabilities file, IR detector predictions file).
    """
    clean, ambiguous = common_tracks.fc_tracks(Path(view), trimmed)
    key_of = dict(common_tracks.ir_frames(trimmed))
    types = view_types(view, trimmed, clean)
    hits, report = decide(clean, key_of, types, unmarked, marked, trimmed)
    report['clean_tracks'] = len(clean)
    out = dict(trimmed)
    copied: set[str] = set()
    report['rules'] = list(RULES)
    # a view hit by several rules keeps the object of the last one
    for rule in ('R1', 'R2', 'R3'):
        for (key, i), obj in hits[rule]:
            if key not in copied:
                out[key] = list(out[key])
                copied.add(key)
            out[key][i] = obj
    minority, report['units']['R4'] = withdraw_minority(clean, key_of, out)
    # snapshot read by the minority steps: it shares out's lists, so copied restarts and changed lists are copied again
    before_minority = dict(out)
    copied.clear()
    for (key, i), obj in minority:
        if key not in copied:
            out[key] = list(out[key])
            copied.add(key)
        out[key][i] = obj
    changes, report['identity'] = identity_changes(
        Path(view), before_minority, out,
        module_identity.site_components(Path(view), before_minority, clean + ambiguous), clean, key_of)
    for (key, i), obj in changes:
        if key not in copied:
            out[key] = list(out[key])
            copied.add(key)
        out[key][i] = obj
    # The site groups cover every view of the pseudo-colour frames, so the site reading of before_minority sets each of
    # them: the R4 and identity_changes results above reach only the report.
    site_groups, site_report = module_identity.site_identity(Path(view), before_minority, *map(Path, site_inputs))
    result, site_count = site_withdrawals(site_groups, key_of, before_minority)
    site_count['restored'] = sum(1 for (key, i), obj in result.items()
                                 if obj['label'] == 'hotspot' and out[key][i]['label'] != 'hotspot')
    report['identity']['site'] = dict(site_count, registration=site_report)
    for (key, i), obj in sorted(result.items()):
        if out[key][i] == obj:
            continue
        if key not in copied:
            out[key] = list(out[key])
            copied.add(key)
        out[key][i] = obj
    report['views']['R4'] = sum(a['label'] == 'hotspot' and b['label'] != 'hotspot'
                                for k in out if out[k] is not before_minority[k]
                                for a, b in zip(before_minority[k], out[k]))
    return out, report



def completions(
    groups: list[list[module_identity.View]], state: Submission, key_of: dict[str, str]
) -> list[tuple[tuple[str, int], dict[str, Any]]]:
    """New ``hotspot`` objects for the ``solar_panel`` views of mostly flagged groups, each with its group's reason."""
    changes = []
    for g in groups:
        views = sorted(g)
        n = len(views)
        if n < MIN_VIEWS or module_identity.conflicting(views):
            continue
        flagged = [v for v in views if state[key_of[v[0]]][v[1]]['label'] == 'hotspot']
        k = len(flagged)
        if not (FRACTION[0] * k >= FRACTION[1] * n and k < n):
            continue
        reasons = [state[key_of[f]][i].get('reason') for f, i in flagged]
        count = collections.Counter(reasons)
        top = max(count.values())
        reason = next(r for r in reasons if count[r] == top)
        for f, i in views:
            obj = state[key_of[f]][i]
            if obj['label'] == 'solar_panel':
                changes.append(((key_of[f], i), dict(label='hotspot', points=obj['points'], reason=reason)))
    return changes


def report_of(
    groups: list[list[module_identity.View]], changes: list[tuple[tuple[str, int], dict[str, Any]]],
    key_of: dict[str, str], identity: dict[str, Any]
) -> dict[str, Any]:
    """Completion counts, in total and per component of the frames linked by the groups."""
    frame_of = {key_of[f]: f for f in key_of}
    done = {(frame_of[key], i) for (key, i), _ in changes}
    modules = [g for g in groups if any(v in done for v in g)]
    parent: dict[str, str] = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in groups:
        frames = sorted({f for f, _ in g})
        for f in frames[1:]:
            parent[root(frames[0])] = root(f)
        root(frames[0])  # registers the frame of a single-frame group
    members: dict[str, set[str]] = collections.defaultdict(set)
    for f in list(parent):
        members[root(f)].add(f)
    name = {f: min(m) for m in members.values() for f in m}
    by_component: dict[str, dict[str, int]] = {}
    for g in modules:
        c = by_component.setdefault(name[g[0][0]], dict(views=0, modules=0))
        c['modules'] += 1
        c['views'] += sum(v in done for v in g)
    return dict(views=len(changes), modules=len(modules), by_component=dict(sorted(by_component.items())),
                identity=identity)


def apply_identity_completion(
    view: Path, state: Submission, student_testing: Path, ir_geometry: Path
) -> tuple[Submission, dict[str, Any]]:
    """Apply ``completions`` on the site identity groups of ``state``; returns a new submission and a report."""
    key_of = dict(common_tracks.ir_frames(state))
    groups, identity = module_identity.site_identity(Path(view), state, student_testing, ir_geometry)
    changes = completions(groups, state, key_of)
    out = dict(state)
    copied: set[str] = set()
    for (key, i), obj in changes:
        if key not in copied:
            out[key] = list(out[key])
            copied.add(key)
        out[key][i] = obj
    return out, report_of(groups, changes, key_of, identity)
