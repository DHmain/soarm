# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline geometry regressions; no rendering, detector or USB connection."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import json
import tempfile
from pathlib import Path
from soarm.pick_place import ROOT, MotionRejected
import numpy as np
import mujoco
from soarm.sim_to_real.adapted_teacher import RealConditionTeacher
from soarm.recording.generate_motion import SimulatorTeacher


# === 자료형/동작 묶음: RealConditionSceneTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class RealConditionSceneTests(unittest.TestCase):
    # === 처리 단위: test_experimental_candidate_requires_matching_plane ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_experimental_candidate_requires_matching_plane(self):
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'together')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError, 'together'):
            RealConditionTeacher(candidate_path='unused')
        # 값 준비/갱신: ROOT → candidate. 다음 사용: task = RealConditionTeacher(candidate_path=candidate, floor_path=floor, start_pose='measured') 에 전달됩니다.
        # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit1234.json' → 나눕니다.
        candidate=ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json'
        # 값 준비/갱신: ROOT → floor. 다음 사용: task = RealConditionTeacher(candidate_path=candidate, floor_path=floor, start_pose='measured') 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/floor_plane_refit1234.json' → 나눕니다.
        floor=ROOT/'context/floor_plane_refit1234.json'
        # 값 준비/갱신: RealConditionTeacher, candidate, floor → task. 다음 사용: archived = json.loads(task.measured_source.read_text())['latest_real_readback'] 에 전달됩니다.
        task=RealConditionTeacher(candidate_path=candidate,floor_path=floor,start_pose='measured')
        # 값 준비/갱신: json, task → archived. 다음 사용: np.testing.assert_allclose(task.measured_start, task.runtime_mapping.convert(archived)) 에 전달됩니다.
        archived=json.loads(task.measured_source.read_text())['latest_real_readback']
        np.testing.assert_allclose(task.measured_start,task.runtime_mapping.convert(archived))
        self.assertGreater(np.rad2deg(task.model.actuator_ctrlrange[3,1]),80)
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → path. 다음 사용: path.write_text(json.dumps(wrong)) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'wrong_floor.json' → 나눕니다.
            path=Path(temp)/'wrong_floor.json'
            # 값 준비/갱신: floor, json → wrong. 다음 사용: path.write_text(json.dumps(wrong)) 에 전달됩니다.
            wrong=json.loads(floor.read_text());wrong['candidate_sha256']='wrong'
            path.write_text(json.dumps(wrong))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'not bound')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError, 'not bound'):
                RealConditionTeacher(candidate_path=candidate,floor_path=path,start_pose='zero')

    # === 처리 단위: test_22mm_cube_is_isolated_and_resets_at_surface ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_22mm_cube_is_isolated_and_resets_at_surface(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: np.testing.assert_allclose(task.model.geom('cube').size, [0.011] * 3) 에 전달됩니다.
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022)
        # 계산 순서: [0.011] 와 3 → 곱합니다 (배열이면 원소별 곱).
        np.testing.assert_allclose(task.model.geom('cube').size,[.011]*3)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.001)
        task.reset()
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.001)
        self.assertAlmostEqual(SimulatorTeacher(start_pose='zero').model.geom('cube').size[0],.0125)

    # === 처리 단위: test_plane_aligned_table_and_cube_bottom_match_guard_plane ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_plane_aligned_table_and_cube_bottom_match_guard_plane(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: m, d = (task.model, task.data) 에 전달됩니다.
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        # 값 준비/갱신: task → (m, d). 다음 사용: table = m.geom('table').id 에 전달됩니다.
        m,d=task.model,task.data
        # 값 준비/갱신: m → table. 다음 사용: rotation = d.geom_xmat[table].reshape(3, 3) 에 전달됩니다.
        table=m.geom('table').id
        # 값 준비/갱신: d, table → rotation. 다음 사용: np.testing.assert_allclose(rotation[:, 2], task.floor.normal, atol=1e-10) 에 전달됩니다.
        rotation=d.geom_xmat[table].reshape(3,3)
        np.testing.assert_allclose(rotation[:,2],task.floor.normal,atol=1e-10)
        # 값 준비/갱신: d, m, rotation, table → top. 다음 사용: self.assertAlmostEqual(top @ task.floor.normal + task.floor.offset, 0.0, places=10) 에 전달됩니다.
        # 계산 순서: rotation[:, 2] 와 m.geom_size[table, 2] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: d.geom_xpos[table] 와 rotation[:, 2] * m.geom_size[table, 2] → 더합니다.
        top=d.geom_xpos[table]+rotation[:,2]*m.geom_size[table,2]
        # 계산 순서: top 와 task.floor.normal → 행렬 곱을 계산합니다.
        # 계산 순서: top @ task.floor.normal 와 task.floor.offset → 더합니다.
        self.assertAlmostEqual(top@task.floor.normal+task.floor.offset,0.,places=10)
        # 값 준비/갱신: d → center. 다음 사용: self.assertAlmostEqual(center @ task.floor.normal + task.floor.offset, 0.011, places=9) 에 전달됩니다.
        center=d.body('cube').xpos
        # 계산 순서: center 와 task.floor.normal → 행렬 곱을 계산합니다.
        # 계산 순서: center @ task.floor.normal 와 task.floor.offset → 더합니다.
        self.assertAlmostEqual(center@task.floor.normal+task.floor.offset,.011,places=9)
        task.reset()
        # 계산 순서: d.body('cube').xpos 와 task.floor.normal → 행렬 곱을 계산합니다.
        # 계산 순서: d.body('cube').xpos @ task.floor.normal 와 task.floor.offset → 더합니다.
        self.assertAlmostEqual(d.body('cube').xpos@task.floor.normal+task.floor.offset,.011,places=9)

    # === 처리 단위: test_cube_approach_separate_from_box_rim_only_in_aligned_experiment ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_cube_approach_separate_from_box_rim_only_in_aligned_experiment(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: self.assertAlmostEqual(task.approach_clearance({'top_z_m': 0.018}, {'rim_z_m': 0.05}), 0.065) 에 전달됩니다.
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        self.assertAlmostEqual(task.approach_clearance({'top_z_m':.018},{'rim_z_m':.05}),.065)
        # 값 준비/갱신: RealConditionTeacher → legacy. 다음 사용: self.assertAlmostEqual(legacy.approach_clearance({'top_z_m': 0.018}, {'rim_z_m': 0.05}), 0.08) 에 전달됩니다.
        legacy=RealConditionTeacher(start_pose='zero')
        self.assertAlmostEqual(legacy.approach_clearance({'top_z_m':.018},{'rim_z_m':.05}),.08)
        # 값 준비/갱신: task → (place, clearance). 다음 사용: self.assertGreater(clearance, 0.05) 에 전달됩니다.
        place,clearance=task.placement_plan({'center_world':[.32,.09,.02],'rim_z_m':.05},.053)
        self.assertGreater(clearance,.05)

    # === 처리 단위: test_dropped_cube_stops_transport ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_dropped_cube_stops_transport(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: task.check_contacts(task, 'transfer') 에 전달됩니다.
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'Cube lost during transport')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'Cube lost during transport'):
            task.check_contacts(task,'transfer')

    # === 처리 단위: test_bare_fingers_mount_table_and_reset_height ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_bare_fingers_mount_table_and_reset_height(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: self.assertAlmostEqual(task.data.body('cube').xpos[2], 0.0025) 에 전달됩니다.
        task=RealConditionTeacher(start_pose='zero');m=task.model
        # 값 준비/갱신: i, m, range → names. 다음 사용: self.assertNotIn('fixed_pad', names) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. range(m.ngeom)에서 값을 꺼내 i에 대입합니다.
        #   마지막: m.geom(i).name를 계산하여 리스트에 순서대로 모읍니다.
        names=[m.geom(i).name for i in range(m.ngeom)]
        self.assertNotIn('fixed_pad',names);self.assertNotIn('moving_pad',names)
        np.testing.assert_allclose(m.geom('real_mount_fixture').size,[.05,.05,.005])
        # 계산 순서: m.geom('table').pos[2] 와 m.geom('table').size[2] → 더합니다.
        self.assertAlmostEqual(m.geom('table').pos[2]+m.geom('table').size[2],-.01)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0025)
        self.assertAlmostEqual(m.camera('front').pos[2],.54)
        task.reset()
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0025)
        self.assertAlmostEqual(m.camera('front').pos[2],.54)

    # === 처리 단위: test_legacy_geometry_and_motion_thresholds_unchanged ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_legacy_geometry_and_motion_thresholds_unchanged(self):
        # 값 준비/갱신: RealConditionTeacher → a. 다음 사용: np.testing.assert_array_equal(a.model.jnt_range, b.model.jnt_range) 에 전달됩니다.
        a=RealConditionTeacher(start_pose='zero');b=SimulatorTeacher(start_pose='zero')
        self.assertGreaterEqual(b.model.geom('fixed_pad').id,0)
        # 계산 순서: b.model.geom('table').pos[2] 와 b.model.geom('table').size[2] → 더합니다.
        self.assertAlmostEqual(b.model.geom('table').pos[2]+b.model.geom('table').size[2],0)
        np.testing.assert_array_equal(a.model.jnt_range,b.model.jnt_range)
        self.assertEqual(a.MIN_SINGULAR_VALUE,b.MIN_SINGULAR_VALUE)
        self.assertEqual(a.VERTICAL_XY_TOL,b.VERTICAL_XY_TOL)

    # === 처리 단위: test_measured_start_and_control_limits_use_current_mapping ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_measured_start_and_control_limits_use_current_mapping(self):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: np.testing.assert_allclose(task.data.qpos[:6], task.measured_start) 에 전달됩니다.
        task=RealConditionTeacher(start_pose='measured')
        np.testing.assert_allclose(task.data.qpos[:6],task.measured_start)
        self.assertEqual(task.initial_pose['mode'],'archived_measured_real_pose')
        # 값 준비/갱신: np, task → mapped. 다음 사용: lower = np.min(mapped, axis=1) 에 전달됩니다.
        # 계산 순서: task.runtime_mapping.ranges 와 task.runtime_mapping.scale[:, None] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: task.runtime_mapping.ranges * task.runtime_mapping.scale[:, None] 와 task.runtime_mapping.offset[:, None] → 더합니다.
        mapped=np.deg2rad(task.runtime_mapping.ranges*task.runtime_mapping.scale[:,None]+task.runtime_mapping.offset[:,None])
        # 값 준비/갱신: mapped, np → lower. 다음 사용: self.assertTrue(np.all(task.model.actuator_ctrlrange[:, 0] >= lower - 1e-09)) 에 전달됩니다.
        lower=np.min(mapped,axis=1);upper=np.max(mapped,axis=1)
        # 계산 순서: lower 와 1e-09 → 뺍니다.
        self.assertTrue(np.all(task.model.actuator_ctrlrange[:,0]>=lower-1e-9))
        # 계산 순서: upper 와 1e-09 → 더합니다.
        self.assertTrue(np.all(task.model.actuator_ctrlrange[:,1]<=upper+1e-9))
        # A wrist command beyond the measured domain must not be admitted.
        self.assertLess(np.rad2deg(task.model.actuator_ctrlrange[3,1]),70)
