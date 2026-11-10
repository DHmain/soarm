# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Analytic sensor geometry and rejection tests; no detector execution or truth-driven runtime."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import sys
from pathlib import Path
import unittest
import numpy as np
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.perception.geometry import (RGBDFrame,Detection,PositionEstimator,PerceptionRejected,
                                       GeometryConfig,fit_box_rim,square_yaw,highest_supported_plane)

# === 자료형/동작 묶음: RGBDGeometry; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class RGBDGeometry(unittest.TestCase):
    # === 처리 단위: frame ===
    # 입력: self, depth (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, tests/test_live_monitor.py, tests/test_perception_geometry.py
    def frame(self,depth=None):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → (h, w). 다음 사용: return RGBDFrame(np.zeros((h, w, 3), np.uint8), np.ones((h, w)) * 0.5 if depth is None else depth, T, 60.0, 'front', 0.0) 에 전달됩니다.
        h,w=48,64
        # 값 준비/갱신: np → T. 다음 사용: return RGBDFrame(np.zeros((h, w, 3), np.uint8), np.ones((h, w)) * 0.5 if depth is None else depth, T, 60.0, 'front', 0.0) 에 전달됩니다.
        T=np.eye(4);T[:3,3]=[.2,-.1,.5]
        # --- 결과 반환: RGBDFrame(np.zeros((h, w, 3), np.uint8), np.ones((h, w)) * 0.5 if depth is None else depth, T, 60.0, 'front', 0.0)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: np.ones((h, w)) 와 0.5 → 곱합니다 (배열이면 원소별 곱).
        return RGBDFrame(np.zeros((h,w,3),np.uint8),np.ones((h,w))*.5 if depth is None else depth,T,60.,'front',0.)

    # === 처리 단위: test_project_unproject_rotated_camera_roundtrip ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_project_unproject_rotated_camera_roundtrip(self):
        # 값 준비/갱신: self → f. 다음 사용: f = RGBDFrame(f.rgb, f.depth, T, 60, 'front', 0) 에 전달됩니다.
        f=self.frame();T=f.camera_to_world.copy();a=.4
        # 값 준비/갱신: a, np → T[:3, :3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        T[:3,:3]=[[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]
        # 값 준비/갱신: RGBDFrame, T, f → f. 다음 사용: np.testing.assert_allclose(f.project(f.unproject(pixels, depths)), pixels, atol=1e-12) 에 전달됩니다.
        f=RGBDFrame(f.rgb,f.depth,T,60,'front',0)
        # 값 준비/갱신: np → pixels. 다음 사용: np.testing.assert_allclose(f.project(f.unproject(pixels, depths)), pixels, atol=1e-12) 에 전달됩니다.
        pixels=np.array([[0.,0.],[31.5,23.5],[63.,47.]])
        # 값 준비/갱신: np → depths. 다음 사용: np.testing.assert_allclose(f.project(f.unproject(pixels, depths)), pixels, atol=1e-12) 에 전달됩니다.
        depths=np.array([.2,.4,.6])
        np.testing.assert_allclose(f.project(f.unproject(pixels,depths)),pixels,atol=1e-12)

    # === 처리 단위: test_mujoco_camera_axes_and_snapshot_copy ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_mujoco_camera_axes_and_snapshot_copy(self):
        # 값 준비/갱신: self → f. 다음 사용: self.assertFalse(f.depth.flags.writeable) 에 전달됩니다.
        f=self.frame();p=f.unproject(np.array([[31.5,23.5],[37.5,17.5]]),np.array([.5,.5]))
        np.testing.assert_allclose(p[0],[.2,-.1,0])
        self.assertGreater(p[1,0],p[0,0]);self.assertGreater(p[1,1],p[0,1])
        self.assertFalse(f.depth.flags.writeable)

    # === 처리 단위: test_invalid_depth_and_camera_transform_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_invalid_depth_and_camera_transform_rejected(self):
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):self.frame().unproject([[0,0]],[float('nan')])
        # 값 준비/갱신: self → f. 다음 사용: RGBDFrame(f.rgb, f.depth, T, 60, 'front', 0) 에 전달됩니다.
        f=self.frame();T=np.eye(4);T[0,0]=2
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):RGBDFrame(f.rgb,f.depth,T,60,'front',0)

    # === 처리 단위: test_empty_or_wrong_color_detection_does_not_create_pose ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_empty_or_wrong_color_detection_does_not_create_pose(self):
        # 값 준비/갱신: Detection, PositionEstimator, self → result. 다음 사용: self.assertFalse(result['poses']) 에 전달됩니다.
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),.99,'test')])
        self.assertFalse(result['poses']);self.assertEqual(result['status'],'incomplete')

    # === 처리 단위: test_negative_depth_with_colored_pixels_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_negative_depth_with_colored_pixels_rejected(self):
        # 값 준비/갱신: self → f. 다음 사용: frame = RGBDFrame(rgb, -np.ones((48, 64)), f.camera_to_world, 60, 'front', 0) 에 전달됩니다.
        f=self.frame();rgb=f.rgb.copy();rgb[:]=[200,10,10]
        # 값 준비/갱신: RGBDFrame, f, np, rgb → frame. 다음 사용: result = PositionEstimator().estimate(frame, [Detection('cube', (0, 0, 64, 48), 0.99, 'test')]) 에 전달됩니다.
        frame=RGBDFrame(rgb,-np.ones((48,64)),f.camera_to_world,60,'front',0)
        # 값 준비/갱신: Detection, PositionEstimator, frame → result. 다음 사용: self.assertFalse(result['poses']) 에 전달됩니다.
        result=PositionEstimator().estimate(frame,[Detection('cube',(0,0,64,48),.99,'test')])
        self.assertFalse(result['poses'])

    # === 처리 단위: test_low_confidence_does_not_use_geometry_fallback ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_low_confidence_does_not_use_geometry_fallback(self):
        # 값 준비/갱신: Detection, PositionEstimator, self → result. 다음 사용: self.assertIn('confidence', result['rejected'][0]['reason']) 에 전달됩니다.
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),.01,'test')])
        self.assertIn('confidence',result['rejected'][0]['reason'])

    # === 처리 단위: test_partial_rotated_square_rim_center_recovered ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_partial_rotated_square_rim_center_recovered(self):
        # Two adjacent bands only: opposite edges are occluded. No truth pose input to fitter.
        # 값 준비/갱신: np → rng. 다음 사용: x = np.r_[rng.uniform(-0.04, 0.04, n), rng.uniform(0.037, 0.043, n)] 에 전달됩니다.
        rng=np.random.default_rng(2);n=300
        # 값 준비/갱신: n, np, rng → x. 다음 사용: xy = np.column_stack([x, y]) @ R.T + [0.22, 0.09] 에 전달됩니다.
        x=np.r_[rng.uniform(-.04,.04,n),rng.uniform(.037,.043,n)]
        # 값 준비/갱신: n, np, rng → y. 다음 사용: xy = np.column_stack([x, y]) @ R.T + [0.22, 0.09] 에 전달됩니다.
        y=np.r_[rng.uniform(-.043,-.037,n),rng.uniform(-.04,.04,n)]
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → yaw. 다음 사용: self.assertLess(abs(square_yaw(angle - yaw)), 0.03) 에 전달됩니다.
        yaw=.25;R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        # 값 준비/갱신: R, np, x, y → xy. 다음 사용: points = np.column_stack([xy, np.full(2 * n, 0.048)]) 에 전달됩니다.
        # 계산 순서: np.column_stack([x, y]) 와 R.T → 행렬 곱을 계산합니다.
        # 계산 순서: np.column_stack([x, y]) @ R.T 와 [0.22, 0.09] → 더합니다.
        xy=np.column_stack([x,y])@R.T+[.22,.09]
        # 값 준비/갱신: n, np, xy → points. 다음 사용: center, _, angle, _, _ = fit_box_rim(points, 0.086, 0.074) 에 전달됩니다.
        # 계산 순서: 2 와 n → 곱합니다 (배열이면 원소별 곱).
        points=np.column_stack([xy,np.full(2*n,.048)])
        # 값 준비/갱신: fit_box_rim, points → (center, _, angle, _, _). 다음 사용: np.testing.assert_allclose(center, [0.22, 0.09], atol=0.001) 에 전달됩니다.
        center,_,angle,_,_=fit_box_rim(points,.086,.074)
        np.testing.assert_allclose(center,[.22,.09],atol=.001)
        # 계산 순서: angle 와 yaw → 뺍니다.
        self.assertLess(abs(square_yaw(angle-yaw)),.03)

    # === 처리 단위: test_invalid_geometry_configuration_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_invalid_geometry_configuration_rejected(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):GeometryConfig(cube_size=-.01)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):GeometryConfig(box_inner_size=.2)

    # === 처리 단위: test_nan_confidence_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_nan_confidence_rejected(self):
        # 값 준비/갱신: Detection, PositionEstimator, float, self → result. 다음 사용: self.assertFalse(result['poses']) 에 전달됩니다.
        result=PositionEstimator().estimate(self.frame(),[Detection('cube',(0,0,64,48),float('nan'),'test')])
        self.assertFalse(result['poses'])
        self.assertIn('Invalid detector confidence',result['rejected'][0]['reason'])

    # === 처리 단위: test_rim_plane_rejects_sparse_occluding_depth_pixels ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_rim_plane_rejects_sparse_occluding_depth_pixels(self):
        # 값 준비/갱신: np → z. 다음 사용: points = np.column_stack([np.zeros(len(z)), np.zeros(len(z)), z]) 에 전달됩니다.
        z=np.r_[np.full(1000,.03),np.full(60,.048),np.linspace(.06,.1,12)]
        # 값 준비/갱신: len, np, z → points. 다음 사용: self.assertAlmostEqual(highest_supported_plane(points), 0.048) 에 전달됩니다.
        points=np.column_stack([np.zeros(len(z)),np.zeros(len(z)),z])
        self.assertAlmostEqual(highest_supported_plane(points),.048)

    # === 처리 단위: test_single_rim_side_is_not_enough ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_single_rim_side_is_not_enough(self):
        # 값 준비/갱신: np → points. 다음 사용: fit_box_rim(points, 0.086, 0.074) 에 전달됩니다.
        points=np.column_stack([np.linspace(-.04,.04,100),np.full(100,-.04),np.full(100,.048)])
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):fit_box_rim(points,.086,.074)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()
