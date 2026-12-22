"""SO-101 sequence builders. No motor writes. Switch only at the red lift waypoint."""
import math
import sys
from pathlib import Path
from real_red_pick import WAYPOINTS, JAW_OPEN, JAW_GRASP, clamp_pose

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua_train.policy_client import query_policy


def step(label, arm, jaw, seconds):
    target = [*arm, jaw]
    if len(target) != 6 or any(type(x) is not int for x in target) or clamp_pose(target) != target:
        raise ValueError('Invalid waypoint: '+label)
    return label, target, seconds


def pick_color(store, color):
    if color not in ('red', 'blue', 'green') or color not in store:
        raise ValueError('Missing grasp point: '+color)
    p = store[color]
    return [step('hover_'+color, p['hover'], JAW_OPEN, 2.2),
            step('at_'+color, p['at_block'], JAW_OPEN, 2.0),
            step('grip_'+color, p['at_block'], JAW_GRASP, 2.2),
            step('lift_'+color, p['lift'], JAW_GRASP, 1.5)]


def place_back_red(store):
    red = store['red']
    return [step('lower_red', red['at_block'], JAW_GRASP, 1.8),
            step('return_red', red['at_block'], JAW_OPEN, 1.8),
            step('clear_red', red['hover'], JAW_OPEN, 2.0)]


def redirect_to(store, goal):
    if goal not in ('blue','green'):
        raise ValueError('Invalid switch')
    return [step('ready_lift',store['ready_lift'],JAW_OPEN,3.0)] + pick_color(store,goal)


def delivery(store, color):
    # A lateral transfer requires its own validated intermediate pose.
    mid = WAYPOINTS['carry_mid'][:5] if color=='red' else store[color]['carry_mid']
    return [step('carry_'+color,mid,JAW_GRASP,1.4),
            step('above_tray',store['above_tray'],JAW_GRASP,1.5),
            step('release',store['above_tray'],JAW_OPEN,1.8),
            step('retreat',WAYPOINTS['retreat'][:5],JAW_OPEN,2.0),
            step('park_safe',store['park_safe'],WAYPOINTS['park_safe'][5],3.0)]


def switch_plan(store, goal, before, observe, query=query_policy):
    if goal not in ('blue','green') or goal not in store:
        raise ValueError('Missing switch goal')
    for stage in (1,2):
        current, tel = observe()
        jaw = 'jaw_rad' if tel.get('jaw_rad') is not None else 'jaw_ticks'
        for key in ('frame_age_s',jaw,'arm_qvel_norm','exec_delay_s'):
            if type(tel.get(key)) not in (float,int) or not math.isfinite(tel[key]):
                raise ValueError('Missing telemetry: '+key)
        if not 0 <= tel['frame_age_s'] <= .35:
            raise ValueError('Stale frame')
        r = query(before,current,goal,tel,stage=stage,timeout=5.)
        if r.get('format_valid') is not True or type(r.get('reobserve')) is not bool:
            raise ValueError('Invalid model reply')
        if r['reobserve']:
            continue
        pair = (r.get('state_est'),r.get('action'))
        if pair == ('held','place_back'):
            first = place_back_red(store)
        elif pair == ('empty','redirect'):
            first = []
        else:
            raise ValueError('Needs localization or state review')
        return dict(decision=r,stage=stage,return_steps=first,
                    after_empty_confirmation=redirect_to(store,goal),
                    motion_allowed=False)
    raise ValueError('No decision after reobservation')
