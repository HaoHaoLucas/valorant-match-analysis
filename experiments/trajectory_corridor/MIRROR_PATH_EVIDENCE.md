# Reviewing mirrored contacts and map constraints

These optional filters operate on review proposals. They leave the V2 routes,
observations and default solver untouched. Supply the original detector bundle,
its matching route and the map entry from the recording configuration.

```python
from experiments.trajectory_corridor.mirrored_brackets import proposals
from experiments.trajectory_corridor.mirror_path_evidence import evaluate, physical_proposals

base = proposals(route, source)
identity = evaluate(raw, route, source)
geometry = physical_proposals(route, source, base)
both = evaluate(raw, route, source, physical=True)
```

The identity check retains the mirrored bracket gates, including the unique
observed teammate and the implausibly fast return. It matches detector ticks
to the route by exact video time. Near the disputed site it requires at least
three distinct opponent detections on each side, separated from the contact
by 150–700 ms, with an explicit team color on at least one tick. The returning
player needs three team-color confirmations within 500 ms. Simultaneous
portraits, sustained contradictory color, cuts and verified displacements
veto a repair. Identity scores and color come from the same recording and
can have correlated errors. Counts in `identity_evidence` describe ticks.

The physical check accepts dense native-time proposals with observed outer
anchors. It checks every intervening valid frame and both boundary edges.
A failing edge exceeds eight plot units per second or leaves the registered
walk mask, including a blocked diagonal corner. For each contiguous conflict
lasting at most 2.5 seconds the filter tries a local straight segment or a
registered map detour. It preserves outer anchors, limits movement to two
plot units per point and rechecks the full proposal. Unverified geometry,
unreachable segments, Bind, teleport-capable agents and recorded movement
exceptions cause abstention. A zero `physical_evidence.changed_points` means
the original candidate passed unchanged.

Artwork describes a tolerant two-dimensional footprint. It cannot establish
height, line of sight, or exact collisions with all in-game walls. Keep
accepted points as estimates and score them on a frozen clock only after
generating proposals. Neither filter takes replay coordinates.
