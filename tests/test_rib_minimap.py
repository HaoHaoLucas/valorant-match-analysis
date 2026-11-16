"""Lock rib.gg S8 mapping against a live Lotus freeze-end frame."""

from team_analysis.minimap import rib_to_plot

LOTUS_BOUNDS = {"min": {"x": 300.0, "y": -5500.0}, "max": {"x": 11000.0, "y": 6550.0}}

# Nearest snapshot to freezetimeEndT on rib.gg/matches/10 map 10-m1 round 1,
# paired with SVG translate() from the same page.
LOTUS_FREEZE = [
    ((6773.3, 3423.8), (70.398, 42.603)),  # viper B
    ((7380.6, 4568.5), (78.730, 38.212)),  # vyse B
    ((6676.6, 5649.7), (86.555, 43.308)),  # omen B
    ((4946.5, -3352.0), (21.151, 55.909)),  # raze B
    ((5406.9, -3383.7), (20.872, 52.555)),  # fade B
    ((3403.7, 2589.3), (64.358, 67.126)),  # fade A
    ((3403.7, 2889.0), (66.515, 67.093)),  # neon A
    ((3111.0, 2519.9), (63.855, 69.279)),  # vyse A
    ((3402.4, 2681.2), (65.042, 67.108)),  # raze A
    ((3165.5, 2626.6), (64.625, 68.849)),  # omen A
]


def test_lotus_s8_matches_rib_replay():
    for (x, y), (ex, ey) in LOTUS_FREEZE:
        px, py = rib_to_plot(x, y, LOTUS_BOUNDS, "lotus")
        assert abs(px - ex) < 0.1
        assert abs(py - ey) < 0.1
