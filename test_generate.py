import math
import unittest
from generate import LENGTH, pose, rotation, matvec, mul, TREE, hierarchy


class AnimationChecks(unittest.TestCase):
    def test_motion(self):
        self.assertEqual(set(hierarchy()[1]),set(TREE))
        for mode,n in LENGTH.items():
            self.assertEqual(pose(0,mode)[:2],pose(n,mode)[:2])
            for i in range(n):
                root,local,data=pose(i,mode)
                phase,upper,lower,k1,k2,g1,g2=data
                world,points={},{}
                for name,(parent,offset,_) in TREE.items():
                    basis=world.get(parent,rotation())
                    world[name]=mul(basis,rotation(*reversed(local[name])))
                    points[name]=tuple(a+b for a,b in zip(points.get(parent,root),matvec(basis,offset)))
                for j,(s,knee,gap) in enumerate((('.L',k1,g1),('.R',k2,g2))):
                    a,b,c,t=[points[name+s] for name in ('thigh','shin','foot','toe')]
                    self.assertAlmostEqual(math.dist(a,b),40)
                    self.assertAlmostEqual(math.dist(b,c),36)
                    self.assertAlmostEqual(math.dist(a,c)**2,40**2+36**2+2880*math.cos(math.radians(knee)))
                    heel=c[1]+matvec(world['foot'+s],(0,-9,-6))[1]
                    tip=t[1]+matvec(world['toe'+s],(0,0,8))[1]
                    self.assertAlmostEqual(min(heel,t[1],tip),gap)
                    self.assertGreaterEqual(gap,0.)
                    if mode!='mix':
                        self.assertEqual(gap<.001,(i+j*n//2)%n<=(19 if mode=='walk' else 7))
                if 0<lower<1:
                    self.assertAlmostEqual(g2,0)
                self.assertTrue(0<k1<115 and 0<k2<115)


if __name__=='__main__':
    unittest.main()
