"""The methods by name.

  native            the policy's own speed
  uniform@3         3 rows per step everywhere
  fw11@3            module 1: 3 rows per step, native speed for 11 rows after every executed gripper flip
  pcr@3             the same with windows of your own (default 7 rows after closing, 11 after opening: medians of the LIBERO bench)
  tve@2/3           module 1 + module 2 without training: 2x while the gripper is open, 3x while it is closed (windows 11 / 11)
  tve_predictive@2/3  FW-11 + fixed TVE + multi-step predictive reconstruction
  tve_predictive1@2/3  same with prediction horizon 1
  tve@m.json:0.01   module 1 + module 2 with a trained model file and cost 0.01 (success probability per second)"""
import json
from pathlib import Path

from .retimer import Retimer
from .tve import TVE

LIBERO_WINDOWS = Path(__file__).resolve().parent / 'windows_libero.json'
NAMES = (
    'native', 'uniform', 'fw11', 'pcr', 'tve',
    'predictive1', 'predictive', 'predictive_gated', 'predictive6d',
    'tve_predictive1', 'tve_predictive',
)


def parse(method):
    """-> (name, speed); for tve the second item is (open speed, closed speed) or (model file, cost)."""
    name, _, speed = method.partition('@')
    if name not in NAMES:
        raise ValueError('unknown method %r, use one of %s' % (name, ', '.join(NAMES)))
    if name == 'native':
        if speed not in ('', '1'):
            raise ValueError('native has no speed')
        return name, 1.0
    if name in ('tve', 'tve_predictive1', 'tve_predictive'):
        path, colon, cost = speed.rpartition(':')
        if colon and path.endswith('.json'):
            if name != 'tve':
                raise ValueError('combined predictive candidate requires fixed OPEN/CLOSED rates')
            return name, (path, float(cost))
        a, slash, b = speed.partition('/')
        if not slash or min(float(a), float(b)) < 1:
            raise ValueError('write tve@OPEN/CLOSED, e.g. tve@2/3, or tve@model.json:COST')
        return name, (float(a), float(b))
    if not speed or float(speed) <= 1.0:
        raise ValueError('%s needs a speed above 1, e.g. %s@2' % (name, name))
    return name, float(speed)


def make_retimer(method, native_rows=5, windows=None, tve=None, **kw):
    """native_rows: rows per query at native speed (pi0.5 LIBERO 5, Fast-WAM 10).  windows: (W_close, W_open) of `pcr` and `tve`
    (measure your own on another gripper).  tve: a TVE object instead of the one the name describes.  kw: H_used, close_sign, ..."""
    name, s = parse(method)
    if tve is not None and name != 'tve':
        raise ValueError('the tve argument belongs to method tve')
    if name == 'native':
        kw.pop('H_used', None)
        return Retimer('native', 1.0, N=native_rows, **kw)
    if name == 'uniform':
        return Retimer('uniform', s, **kw)
    if name == 'pcr':
        if windows is None:
            w = json.loads(LIBERO_WINDOWS.read_text())['levels']['1.0']; windows = w['W_close'], w['W_open']
        return Retimer('pcr', s, W_close=windows[0], W_open=windows[1], **kw)
    if name in ('predictive1', 'predictive', 'predictive_gated', 'predictive6d'):
        from .predictive_controller import PredictiveController
        ctrl = PredictiveController(
            horizon=1 if name == 'predictive1' else 4,
            enable_gate=(name == 'predictive_gated'),
            enable_rotation=(name == 'predictive6d'),
        )
        return Retimer('pcr', s, W_close=11, W_open=11, response=ctrl, **kw)
    if name == 'fw11':
        return Retimer('pcr', s, W_close=11, W_open=11, **kw)
    close, open_ = windows or (11, 11)
    if name in ('tve_predictive1', 'tve_predictive'):
        from .predictive_controller import PredictiveController
        return Retimer('pcr', 1.0, W_close=close, W_open=open_, tve=TVE(*s),
                       response=PredictiveController(horizon=1 if name == 'tve_predictive1' else 4), **kw)
    if tve is None:
        tve = TVE(model=json.loads(Path(s[0]).read_text()), cost=s[1]) if isinstance(s[0], str) else TVE(*s)
    return Retimer('pcr', 1.0, W_close=close, W_open=open_, tve=tve, **kw)
