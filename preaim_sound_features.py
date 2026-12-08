"""Encode observable sounds without simulator-only source information."""
import itertools

TYPES = ('gunshot', 'footstep', 'jump', 'land_soft', 'land_hard', 'reload', 'unknown')
DIRECTIONS = ('left', 'center', 'right', 'unknown')
DISTANCES = ('near', 'mid', 'far', 'unknown')
PAIRS = tuple(itertools.product(DIRECTIONS, DISTANCES)) + (('self', 'self'),)
BINS = tuple((kind, direction, distance) for kind in TYPES for direction, distance in PAIRS)
INDEX = {value:i for i,value in enumerate(BINS)}
AGE_CAP_TICKS = 180
SOUND_FEATURES = ['sound:'+':'.join(value) for value in BINS] + ['nonself_gunshot_age_ticks_div180_clipped']


class SoundFeatures:
    def __init__(self):
        self.last_gunshot_tick = None
        self.last_tick = None

    def update(self, observation):
        tick = observation['match_tick']
        assert self.last_tick is None or tick >= self.last_tick
        result = [0.] * len(SOUND_FEATURES)
        for sound in observation['sounds']:
            kind = sound['type'] if sound['type'] in TYPES else 'unknown'
            direction, distance = sound['direction'], sound['distance_band']
            if direction == 'self':
                assert distance == 'self'
            else:
                direction = direction if direction in DIRECTIONS else 'unknown'
                distance = distance if distance in DISTANCES else 'unknown'
            result[INDEX[(kind,direction,distance)]] = 1.
            if kind == 'gunshot' and direction != 'self':
                self.last_gunshot_tick = tick
        result[-1] = (1. if self.last_gunshot_tick is None else
                      min((tick-self.last_gunshot_tick)/AGE_CAP_TICKS, 1.))
        self.last_tick = tick
        return result
