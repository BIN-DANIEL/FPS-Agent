import math

MAPS = ['dust2-cs2-v54', 'mirage-cs2-v54', 'borgo-r3-v54', 'molo-r3-v54', 'nevaio-r3-v54']
FEATURES = ['x','y','z','sin_yaw','cos_yaw','sin_route','cos_route','recently_damaged'] + [
    'map_'+m for m in MAPS] + ['sin_goal_relative','cos_goal_relative','remaining_nav_distance_div160',
    'last_enemy_distance_div160','sin_last_enemy_relative','cos_last_enemy_relative',
    'is_attack','last_enemy_age_ticks_div3600']


def build_features(state, map_id, side):
    assert state['map_id'] == map_id and map_id in MAPS
    assert side in ('attack', 'defend')
    memory = state['enemy_memory']
    if memory['valid']:
        assert memory['distance'] >= 0 and memory['age_ticks'] >= 0
        distance = memory['distance']/160.
        sine, cosine = math.sin(memory['relative_yaw']), math.cos(memory['relative_yaw'])
        age = memory['age_ticks']/3600.
    else:
        distance, sine, cosine, age = -1., 0., 0., -1.
    result = state['features'] + [int(m == map_id) for m in MAPS] + state['goal_features'] + [
        distance, sine, cosine, int(side == 'attack'), age]
    assert len(result) == len(FEATURES) and all(math.isfinite(v) for v in result)
    return result
