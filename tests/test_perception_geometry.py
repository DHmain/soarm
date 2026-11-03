"""Analytic sensor geometry and rejection tests; no detector execution or truth-driven runtime."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.perception.geometry import (RGBDFrame,Detection,PositionEstimator,PerceptionRejected,
                                       GeometryConfig,fit_box_rim,square_yaw,highest_supported_plane)

class RGBDGeometry(unittest.TestCase):
    def frame(self,depth=None):
        h,w=48,64
        T=np.eye(4);T[:3,3]=[.2,-.1,.5]
        return RGBDFrame(np.zeros((h,w,3),np.uint8),np.ones((h,w))*.5 if depth is None else depth,T,60.,'front',0.)

    def test_project_unproject_rotated_camera_roundtrip(self):
        f=self.frame();T=f.camera_to_world.copy();a=.4
        T[:3,:3]=[[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]
        f=RGBDFrame(f.rgb,f.depth,T,60,'front',0)
        pixels=np.array([[0.,0.],[31.5,23.5],[63.,47.]])
        depths=np.array([.2,.4,.6])
        np.testing.assert_allclose(f.project(f.unproject(pixels,depths)),pixels,atol=1e-12)

    def test_mujoco_camera_axes_and_snapshot_copy(self):
        f=self.frame();p=f.unproject(np.array([[31.5,23.5],[37.5,17.5]]),np.array([.5,.5]))
        np.testing.assert_allclose(p[0],[.2,-.1,0])
        self.assertGreater(p[1,0],p[0,0]);self.assertGreater(p[1,1],p[0,1])
        self.assertFalse(f.depth.flags.writeable)

    def test_invalid_depth_and_camera_transform_rejected(self):
        with self.assertRaises(PerceptionRejected):self.frame().unproject([[0,0]],[float('nan')])
        f=self.frame();T=np.eye(4);T[0,0]=2
        with self.assertRaises(ValueError):RGBDFrame(f.rgb,f.depth,T,60,'front',0)

    def test_empty_or_wrong_color_detection_does_not_create_pose(self):
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),.99,'test')])
        self.assertFalse(result['poses']);self.assertEqual(result['status'],'incomplete')

    def test_negative_depth_with_colored_pixels_rejected(self):
        f=self.frame();rgb=f.rgb.copy();rgb[:]=[200,10,10]
        frame=RGBDFrame(rgb,-np.ones((48,64)),f.camera_to_world,60,'front',0)
        result=PositionEstimator().estimate(frame,[Detection('cube',(0,0,64,48),.99,'test')])
        self.assertFalse(result['poses'])

    def test_low_confidence_does_not_use_geometry_fallback(self):
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),.01,'test')])
        self.assertIn('confidence',result['rejected'][0]['reason'])

    def test_partial_rotated_square_rim_center_recovered(self):
        # Two adjacent bands only: opposite edges are occluded. No truth pose input to fitter.
        rng=np.random.default_rng(2);n=300
        x=np.r_[rng.uniform(-.04,.04,n),rng.uniform(.037,.043,n)]
        y=np.r_[rng.uniform(-.043,-.037,n),rng.uniform(-.04,.04,n)]
        yaw=.25;R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        xy=np.column_stack([x,y])@R.T+[.22,.09]
        points=np.column_stack([xy,np.full(2*n,.048)])
        center,_,angle,_,_=fit_box_rim(points,.086,.074)
        np.testing.assert_allclose(center,[.22,.09],atol=.001)
        self.assertLess(abs(square_yaw(angle-yaw)),.03)

    def test_invalid_geometry_configuration_rejected(self):
        with self.assertRaises(ValueError):GeometryConfig(cube_size=-.01)
        with self.assertRaises(ValueError):GeometryConfig(box_inner_size=.2)

    def test_nan_confidence_rejected(self):
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),float('nan'),'test')])
        self.assertFalse(result['poses'])
        self.assertIn('Invalid detector confidence',result['rejected'][0]['reason'])

    def test_rim_plane_rejects_sparse_occluding_depth_pixels(self):
        z=np.r_[np.full(1000,.03),np.full(60,.048),np.linspace(.06,.1,12)]
        points=np.column_stack([np.zeros(len(z)),np.zeros(len(z)),z])
        self.assertAlmostEqual(highest_supported_plane(points),.048)

    def test_single_rim_side_is_not_enough(self):
        points=np.column_stack([np.linspace(-.04,.04,100),np.full(100,-.04),np.full(100,.048)])
        with self.assertRaises(PerceptionRejected):fit_box_rim(points,.086,.074)

if __name__=='__main__':unittest.main()
