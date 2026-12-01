"""Picking our (near-side) players without labels: ~6 movers lower in the frame, bystanders
dropped, one side per track."""

from __future__ import annotations

import numpy as np

from vball_ml.players import Detections, our_side


def scene(frames: int = 100, fps: float = 5.0) -> tuple[Detections, np.ndarray]:
    rng = np.random.default_rng(0)
    rows, ours = [], []
    # 6 of ours (lower in the frame, feet y 0.6-0.8), 6 opponents (feet y 0.45-0.52, smaller),
    # 1 bystander sitting still at the left edge, at our depth
    people = [(0.2 + 0.1 * i, 0.6 + 0.04 * (i % 3), 0.25, True, True) for i in range(6)]
    people += [(0.3 + 0.08 * i, 0.45 + 0.01 * (i % 3), 0.12, False, True) for i in range(6)]
    people += [(0.03, 0.7, 0.2, False, False)]
    for f in range(frames):
        for k, (x, y, h, mine, moves) in enumerate(people):
            jx = 0.08 * np.sin(f / 3 + k) if moves else 0.0  # ~1 m/s, like real play
            jy = 0.01 * np.cos(f / 4 + k) if moves else 0.0
            fx, fy = x + jx + rng.normal(0, 0.002), y + jy
            rows.append((f, k, fx - h / 6, fy - h, fx + h / 6, fy))
            ours.append(mine)
    r = np.array(rows, np.float32)
    det = Detections(r[:, 0].astype(np.int64), r[:, 1].astype(np.int64), r[:, 2:6])
    return det, np.array(ours)


def test_our_six_are_found() -> None:
    d, truth = scene()
    ours, net = our_side(d, 5.0, [(0.0, 20.0)])
    assert net is not None
    assert (ours == truth).mean() > 0.98
    assert not ours[d.track == 12].any()  # the still bystander at our depth is not a player


# --- Tracks that swap person part-way (the owner's name jumped to someone else after a mix-up)


def looks(*people: tuple[int, int], dim: int = 16, noise: float = 0.15) -> np.ndarray:
    """Embeddings for consecutive samples: (person, count) runs, each person a fixed direction."""
    rng = np.random.default_rng(1)
    base = np.eye(dim, dtype=np.float32)
    rows = [base[p] + rng.normal(0, noise, dim) for p, n in people for _ in range(n)]
    e = np.array(rows, np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def test_split_where_the_person_changes() -> None:
    from vball_ml.players import split_cuts

    assert split_cuts(looks((0, 12))) == []  # one person all along: untouched
    assert split_cuts(looks((0, 8), (1, 7))) == [8]
    assert split_cuts(looks((0, 6), (1, 6), (0, 6))) == [6, 12]
    assert split_cuts(looks((0, 6), (1, 2), (0, 6))) == []  # a brief odd crop mid-track: kept


def test_split_tracks_renumbers_pieces_and_moves_boxes() -> None:
    from vball_ml.players import Appearance, Sample, split_tracks

    frames = np.arange(20, dtype=np.int64)
    d = Detections(
        frames, np.zeros(20, np.int64), np.tile([0.1, 0.1, 0.2, 0.4], (20, 1)).astype(np.float32)
    )
    app = Appearance()
    crop = np.zeros((256, 128, 3), np.uint8)
    app.samples[0] = [Sample(int(f), 100.0 + f, crop) for f in range(0, 20, 2)]  # 10 samples
    e = looks((0, 5), (1, 5))
    d2, pieces = split_tracks(d, app, {0: e})
    assert sorted(pieces) == [0, 1]
    # cut between samples at frames 8 and 10: frames 0-8 are the first person, 9+ the second
    assert (d2.track[:9] == 0).all()
    assert (d2.track[9:] == 1).all()
    assert len(pieces[0].samples) == 5
    assert pieces[1].samples[0].frame == 10


def test_names_carry_over_to_the_piece_with_the_picked_photo() -> None:
    from vball_ml.players import carry_over, carry_roster

    # old track 7 spans frames 0-3; its biggest box (its photo) is at frame 3
    old = {str(f): [[100, 100, 200, 300 + 50 * f, 1, 7]] for f in range(4)}
    new_track = np.array([0, 0, 1, 1], np.int64)  # re-tracked: split into 0 and 1
    boxes = np.array([[0.1, 0.1, 0.2, (300 + 50 * f) / 1000] for f in range(4)], np.float32)
    d = Detections(np.arange(4, dtype=np.int64), new_track, boxes)
    mapping = carry_over(old, d)
    assert mapping == {7: 1}
    roster = {"people": [{"name": "Marty", "tracks": [7, 99], "not_tracks": [7]}]}
    assert carry_roster(roster, mapping) == {
        "people": [{"name": "Marty", "tracks": [1], "not_tracks": []}]
    }


def test_photo_is_the_typical_crop_not_one_with_someone_crossing_in_front() -> None:
    from vball_ml.players import Piece, Sample

    crops = [np.full((256, 128, 3), v, np.uint8) for v in (10, 20, 30, 40)]
    e = looks((0, 3), (1, 1))  # the last sample is someone else crossing in front...
    areas = [100.0, 110.0, 105.0, 150.0]  # ...and it's the biggest box
    piece = Piece([Sample(i, a, c) for i, (a, c) in enumerate(zip(areas, crops, strict=True))], e)
    assert piece.photo[0, 0, 0] in (10, 20, 30)
