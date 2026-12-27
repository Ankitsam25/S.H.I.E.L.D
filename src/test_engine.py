"""Behaviour tests for the alarm logic:  python src/test_engine.py"""
from engine import DrowsinessEngine
OPEN = dict(mar=.02, blink=.05, jaw=.0, pitch=-3., eye_closed=.02)
SHUT = dict(mar=.02, blink=.7, jaw=.0, pitch=-3., eye_closed=.98)

def play(segments, fps=20):
    e, t, log = DrowsinessEngine(), 0.0, []
    for dur, f in segments:
        for _ in range(round(dur * fps)): log.append((t, e.update(t, f))); t += 1 / fps
    return log
first = lambda log: next((t for t, s in log if s["alarm"]), None)
blinks = lambda secs: [(2.8, OPEN), (.2, SHUT)] * int(secs / 3)

def test_normal_blinking_never_alarms():
    for fps in (10, 20, 30):
        assert {s["state"] for t, s in play([(9, OPEN)] + blinks(180), fps) if t > 9} == {"ALERT"}
def test_microsleep_alarms_after_one_second_at_any_fps():
    for fps in (8, 15, 30): assert 11.0 <= first(play([(10, OPEN), (3, SHUT)], fps)) - .0 <= 11.3
def test_half_second_closure_is_not_an_alarm(): assert first(play([(10, OPEN), (.5, SHUT), (10, OPEN)])) is None
def test_alarm_stops_after_eyes_reopen():
    log = play([(60, OPEN), (2, SHUT), (5, OPEN)]); assert log[-1][1]["alarm"] is False
def test_repeated_slow_closures_warn():
    log = play([(10, OPEN)] + [(4, OPEN), (.7, SHUT)] * 15); assert log[-1][1]["perclos"] > .08 and any(s["state"] in ("WARNING", "DROWSY") for _, s in log)
def test_sleeping_during_calibration_alarms(): assert first(play([(1, OPEN), (3, SHUT)])) is not None
def test_narrow_eyes_do_not_alarm():
    n = OPEN | dict(blink=.35, eye_closed=.15); assert first(play([(60, n)])) is None
def test_half_open_eyes_that_fool_eyenet_do_not_alarm():
    assert first(play([(10, OPEN), (20, OPEN | dict(blink=.42, eye_closed=.97))])) is None
def test_blinks_after_a_long_closure_do_not_restart_the_alarm():   # seen in the first live run
    log = play([(9, OPEN), (4.5, SHUT), (2, OPEN)] + blinks(60)); assert not any(s["alarm"] for t, s in log if t > 15)
def test_blinks_at_high_perclos_do_not_alarm_but_slow_closures_do():
    start = [(10, OPEN)] + [(3, OPEN), (.9, SHUT)] * 14; t0 = sum(d for d, _ in start)
    assert not any(s["alarm"] for t, s in play(start + [(2, OPEN)] + blinks(12)) if t > t0 + 1.5)
    assert any(s["alarm"] for t, s in play(start + [(2, OPEN), (.6, SHUT)]) if t > t0 + 1.5)
def test_yawns():
    y = OPEN | dict(jaw=.8); assert play([(10, OPEN)] + [(2, y), (5, OPEN)] * 3)[-1][1]["state"] == "WARNING"
def test_yawn_with_a_weak_jaw_score_counts():       # as in real dataset yawns, and with a flickering frame
    y = OPEN | dict(jaw=.12, mar=.62); s = [(10, OPEN), (.6, y), (.1, OPEN), (.8, y), (1, OPEN)]
    for fps in (10, 20, 30): assert play(s, fps)[-1][1]["yawns"] == 1
def test_short_wide_mouth_is_not_a_yawn(): assert play([(10, OPEN)] + [(.8, OPEN | dict(mar=.7)), (1, OPEN)] * 20)[-1][1]["yawns"] == 0
def test_talking_is_not_yawning(): assert play([(10, OPEN)] + [(.4, OPEN | dict(jaw=.7)), (.4, OPEN)] * 50)[-1][1]["yawns"] == 0
def test_head_drop(): assert play([(10, OPEN), (3, OPEN | dict(pitch=25.))])[-1][1]["state"] == "WARNING"
def test_face_lost_while_eyes_shut_alarms(): assert first(play([(10, OPEN), (.7, SHUT), (3, None)])) is not None
def test_face_lost_normally(): 
    log = play([(10, OPEN), (4, None)]); assert log[-1][1]["state"] == "NO FACE" and first(log) is None

if __name__ == "__main__":
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k)
            except AssertionError as e: bad += 1; print("FAIL", k)
    raise SystemExit(bad)
