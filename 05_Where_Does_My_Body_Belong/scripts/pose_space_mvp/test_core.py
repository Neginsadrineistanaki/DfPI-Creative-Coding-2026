import unittest
from core import features, parameters, masked_distance

class MovementContract(unittest.TestCase):
    def setUp(self):
        self.f=dict(arm_span_torso_ratio=1,body_height_torso_ratio=3.2,torso_tilt_deg=0,leg_bend_deg=0)
    def test_each_movement_changes_only_its_parameter(self):
        base=parameters(self.f)
        for source,target,value in [('arm_span_torso_ratio','width_m',2),('body_height_torso_ratio','height_m',4),('torso_tilt_deg','path_angle_deg',15),('leg_bend_deg','floor_rise_m',60)]:
            moved=parameters(dict(self.f,**{source:value}))
            self.assertGreater(moved[target],base[target])
            self.assertEqual([k for k in moved if moved[k]!=base[k]],[target])
    def test_extreme_movements_stay_body_scaled(self):
        p=parameters(dict(arm_span_torso_ratio=100,body_height_torso_ratio=100,torso_tilt_deg=-90,leg_bend_deg=180))
        self.assertEqual(p,dict(width_m=5.5,height_m=4,path_angle_deg=-30,floor_rise_m=.24))
    def test_missing_joint_is_not_invented(self):
        c=[1]*17;c[15]=0
        with self.assertRaises(ValueError):features([[i*10,i*20] for i in range(17)],c)
    def test_occluded_reference_does_not_win_by_zeros(self):
        self.assertEqual(masked_distance([0]*34,[0]*34,[1]*17,[0]*17),float('inf'))
        self.assertEqual(masked_distance([1]*34,[1]*34,[1]*17,[1]*17),0)

if __name__=='__main__':unittest.main()
