import json

from parking.parking_spaces import ParkingSpace, load_parking_spaces


def test_loads_and_scales_parking_spaces(tmp_path):
    filename = tmp_path / "spaces.json"
    filename.write_text(
        json.dumps(
            {
                "frame_width": 100,
                "frame_height": 50,
                "spaces": [
                    {"id": "A01", "points": [[10, 10], [30, 10], [30, 30], [10, 30]]}
                ],
            }
        ),
        encoding="utf-8",
    )
    spaces = load_parking_spaces(filename, (200, 100))
    assert spaces[0].id == "A01"
    assert spaces[0].points == ((20, 20), (60, 20), (60, 60), (20, 60))


def test_point_inside_polygon():
    space = ParkingSpace("A01", ((0, 0), (100, 0), (100, 100), (0, 100)))
    assert space.contains((50, 50))
    assert space.contains((0, 50))
    assert not space.contains((150, 50))
