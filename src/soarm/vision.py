# === 파일 역할: 시뮬레이션 작업의 공통 모델·영상·상태 처리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Simulator RGB/depth observations and geometric labels, separated from runtime detection."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import mujoco
import numpy as np

# === 자료형/동작 묶음: Cameras; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Cameras:
    # === 처리 단위: __init__ ===
    # 입력: self, task, width, height (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, task, width=320, height=240):
        # 값 준비/갱신: task → self.task. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task=task
        # 값 준비/갱신: width → self.width. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.width=width
        # 값 준비/갱신: height → self.height. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.height=height
        # 값 준비/갱신: height, mujoco, task, width → self.renderer. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.renderer=mujoco.Renderer(task.model,height,width)

    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):
        self.renderer.close()

    # === 처리 단위: rgb ===
    # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/episode.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py
    def rgb(self, camera):
        self.renderer.update_scene(self.task.data,camera=camera)
        # --- 결과 반환: self.renderer.render().copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.renderer.render().copy()

    # === 처리 단위: depth ===
    # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/vision.py
    def depth(self, camera):
        self.renderer.enable_depth_rendering()
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            self.renderer.update_scene(self.task.data,camera=camera)
            # --- 결과 반환: self.renderer.render().copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()

    # === 처리 단위: segmentation ===
    # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/vision.py
    def segmentation(self,camera):
        self.renderer.enable_segmentation_rendering()
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            self.renderer.update_scene(self.task.data,camera=camera)
            # --- 결과 반환: self.renderer.render().copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()

    # === 처리 단위: labels ===
    # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/prepare_detection.py
    def labels(self,camera):
        # Training labels only: visible geom IDs, not runtime policy input.
        # 값 준비/갱신: camera, self → seg. 다음 사용: mask = np.isin(seg[:, :, 0], ids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) 에 전달됩니다.
        seg=self.segmentation(camera)
        # 값 준비/갱신: self → m. 다음 사용: geom_groups = [[m.geom('cube').id], [m.geom(n).id for n in ['place_riser', 'box_left', 'box_right', 'box_back', 'box_front']]] 에 전달됩니다.
        m=self.task.model
        # 값 준비/갱신: m, n → geom_groups. 다음 사용: for cls, ids in enumerate(geom_groups): 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. ['place_riser', 'box_left', 'box_right', 'box_back', 'box_front']에서 값을 꺼내 n에 대입합니다.
        #   마지막: m.geom(n).id를 계산하여 리스트에 순서대로 모읍니다.
        geom_groups=[[m.geom('cube').id], [m.geom(n).id for n in ['place_riser','box_left','box_right','box_back','box_front']]]
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → labels. 다음 사용: labels.append([cls, (x0 + x1) / 2 / self.width, (y0 + y1) / 2 / self.height, (x1 - x0) / self.width, (y1 - y0) / self.height]) 에 전달됩니다.
        labels=[]
        # --- 반복 처리: enumerate(geom_groups)에서 항목을 하나씩 받아 (cls, ids)에 넣습니다. ---
        for cls,ids in enumerate(geom_groups):
            # 값 준비/갱신: ids, int, mujoco, np, seg → mask. 다음 사용: ys, xs = np.where(mask) 에 전달됩니다.
            mask=np.isin(seg[:,:,0],ids)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            # 값 준비/갱신: mask, np → (ys, xs). 다음 사용: if len(xs) < 12: 에 전달됩니다.
            ys,xs=np.where(mask)
            # --- 조건 분기: len(xs) < 12를 만족할 때 아래 블록을 실행합니다. ---
            if len(xs)<12:continue
            # 값 준비/갱신: xs → (x0, x1). 다음 사용: labels.append([cls, (x0 + x1) / 2 / self.width, (y0 + y1) / 2 / self.height, (x1 - x0) / self.width, (y1 - y0) / self.height]) 에 전달됩니다.
            # 계산 순서: xs.max() 와 1 → 더합니다.
            x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
            # 계산 순서: y1 와 y0 → 뺍니다.
            # 계산 순서: y1 - y0 와 self.height → 나눕니다.
            # 계산 순서: x1 와 x0 → 뺍니다.
            # 계산 순서: x1 - x0 와 self.width → 나눕니다.
            # 계산 순서: y0 와 y1 → 더합니다.
            # 계산 순서: y0 + y1 와 2 → 나눕니다.
            # 계산 순서: (y0 + y1) / 2 와 self.height → 나눕니다.
            # 계산 순서: x0 와 x1 → 더합니다.
            # 계산 순서: x0 + x1 와 2 → 나눕니다.
            # 계산 순서: (x0 + x1) / 2 와 self.width → 나눕니다.
            labels.append([cls, (x0+x1)/2/self.width,(y0+y1)/2/self.height,(x1-x0)/self.width,(y1-y0)/self.height])
        # --- 결과 반환: labels를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return labels

    # === 처리 단위: unproject ===
    # 입력: self, camera, pixels, depth (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, tests/test_perception_geometry.py
    def unproject(self,camera,pixels,depth):
        # MuJoCo: camera X right, Y up, looks along -Z. Image Y goes down.
        # 값 준비/갱신: self → (m, d). 다음 사용: cam = m.camera(camera).id 에 전달됩니다.
        m,d=self.task.model,self.task.data
        # 값 준비/갱신: camera, m → cam. 다음 사용: fy = self.height / 2 / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2) 에 전달됩니다.
        cam=m.camera(camera).id
        # 값 준비/갱신: cam, m, np, self → fy. 다음 사용: local = np.column_stack([(uv[:, 0] - (self.width - 1) / 2) * z / fy, -(uv[:, 1] - (self.height - 1) / 2) * z / fy, -z]) 에 전달됩니다.
        # 계산 순서: np.deg2rad(m.cam_fovy[cam]) 와 2 → 나눕니다.
        # 계산 순서: self.height 와 2 → 나눕니다.
        # 계산 순서: self.height / 2 와 np.tan(np.deg2rad(m.cam_fovy[cam]) / 2) → 나눕니다.
        fy=(self.height/2)/np.tan(np.deg2rad(m.cam_fovy[cam])/2)
        # 값 준비/갱신: np, pixels → uv. 다음 사용: local = np.column_stack([(uv[:, 0] - (self.width - 1) / 2) * z / fy, -(uv[:, 1] - (self.height - 1) / 2) * z / fy, -z]) 에 전달됩니다.
        uv=np.asarray(pixels)
        # 값 준비/갱신: depth, np → z. 다음 사용: local = np.column_stack([(uv[:, 0] - (self.width - 1) / 2) * z / fy, -(uv[:, 1] - (self.height - 1) / 2) * z / fy, -z]) 에 전달됩니다.
        z=np.asarray(depth)
        # 값 준비/갱신: fy, np, self, uv, z → local. 다음 사용: return local @ d.cam_xmat[cam].reshape(3, 3).T + d.cam_xpos[cam] 에 전달됩니다.
        # 계산 순서: self.height 와 1 → 뺍니다.
        # 계산 순서: self.height - 1 와 2 → 나눕니다.
        # 계산 순서: uv[:, 1] 와 (self.height - 1) / 2 → 뺍니다.
        # 계산 순서: -(uv[:, 1] - (self.height - 1) / 2) 와 z → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -(uv[:, 1] - (self.height - 1) / 2) * z 와 fy → 나눕니다.
        # 계산 순서: self.width 와 1 → 뺍니다.
        # 계산 순서: self.width - 1 와 2 → 나눕니다.
        # 계산 순서: uv[:, 0] 와 (self.width - 1) / 2 → 뺍니다.
        # 계산 순서: uv[:, 0] - (self.width - 1) / 2 와 z → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: (uv[:, 0] - (self.width - 1) / 2) * z 와 fy → 나눕니다.
        local=np.column_stack([(uv[:,0]-(self.width-1)/2)*z/fy,
                              -(uv[:,1]-(self.height-1)/2)*z/fy,-z])
        # --- 결과 반환: local @ d.cam_xmat[cam].reshape(3, 3).T + d.cam_xpos[cam]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: local 와 d.cam_xmat[cam].reshape(3, 3).T → 행렬 곱을 계산합니다.
        # 계산 순서: local @ d.cam_xmat[cam].reshape(3, 3).T 와 d.cam_xpos[cam] → 더합니다.
        return local@d.cam_xmat[cam].reshape(3,3).T+d.cam_xpos[cam]

    # === 처리 단위: capture ===
    # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
    def capture(self, camera):
        """Synchronized immutable-value RGB-D snapshot with camera calibration only."""
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from .perception.geometry import RGBDFrame
        # 값 준비/갱신: self → (m, d). 다음 사용: qpos = d.qpos.copy() 에 전달됩니다.
        m,d=self.task.model,self.task.data
        # 값 준비/갱신: d → qpos. 다음 사용: if d.time != timestamp or not np.array_equal(d.qpos, qpos): 에 전달됩니다.
        qpos=d.qpos.copy();timestamp=float(d.time)
        # 값 준비/갱신: camera, self → rgb. 다음 사용: return RGBDFrame(rgb, depth, T, float(focal), camera, timestamp) 에 전달됩니다.
        rgb=self.rgb(camera);depth=self.depth(camera)
        # --- 조건 분기: d.time != timestamp or not np.array_equal(d.qpos, qpos)를 만족할 때 아래 블록을 실행합니다. ---
        if d.time!=timestamp or not np.array_equal(d.qpos,qpos):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('Simulator changed during RGB/depth acquisition')
        # 값 준비/갱신: camera, m → cid. 다음 사용: T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) 에 전달됩니다.
        cid=m.camera(camera).id
        # 값 준비/갱신: np → T. 다음 사용: return RGBDFrame(rgb, depth, T, float(focal), camera, timestamp) 에 전달됩니다.
        T=np.eye(4);T[:3,:3]=d.cam_xmat[cid].reshape(3,3);T[:3,3]=d.cam_xpos[cid]
        # 값 준비/갱신: cid, m, np, self → focal. 다음 사용: return RGBDFrame(rgb, depth, T, float(focal), camera, timestamp) 에 전달됩니다.
        # 계산 순서: np.deg2rad(m.cam_fovy[cid]) 와 2 → 나눕니다.
        # 계산 순서: self.height 와 2 → 나눕니다.
        # 계산 순서: self.height / 2 와 np.tan(np.deg2rad(m.cam_fovy[cid]) / 2) → 나눕니다.
        focal=(self.height/2)/np.tan(np.deg2rad(m.cam_fovy[cid])/2)
        # --- 결과 반환: RGBDFrame(rgb, depth, T, float(focal), camera, timestamp)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return RGBDFrame(rgb,depth,T,float(focal),camera,timestamp)
