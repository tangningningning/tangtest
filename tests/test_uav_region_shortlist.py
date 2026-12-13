from types import SimpleNamespace as NS
import unittest

from uav.uav_target_optimizer import PredictedDemand, region_shortlist


class RegionShortlistTests(unittest.TestCase):
    def setUp(self):
        uav = NS(node_id='U0', position_xy_m=(0.,0.), fixed_altitude_m=50.,
                 max_3d_communication_distance_m=100.)
        self.slot = NS(uavs=[uav])
        self.motion = NS(max_speed_by_node={'U0':10.}, slot_duration_s=1.)
        cells = {'near': {'cycles':10., 'center_xy_m':(30.,0.)},
                 'north': {'cycles':9., 'center_xy_m':(0.,20.)},
                 'west': {'cycles':8., 'center_xy_m':(-20.,0.)},
                 'unreachable': {'cycles':1e6, 'center_xy_m':(1000.,0.)}}
        self.demand = PredictedDemand(3, (), (cells, cells, cells), True)

    def test_preserve_current_and_old_then_take_two_reachable_regions(self):
        self.assertEqual(region_shortlist(self.slot, self.demand, self.motion, {'U0':(3.,3.)}),
                         {'U0':((0.,0.), (3.,3.), (30.,0.), (0.,20.))})

    def test_causal_load_can_promote_region_and_duplicates_get_no_budget(self):
        self.assertEqual(region_shortlist(self.slot, self.demand, self.motion, {'U0':(0.,0.)},
                                          {'west':1.}),
                         {'U0':((0.,0.), (-20.,0.), (30.,0.))})


if __name__ == '__main__':
    unittest.main()
