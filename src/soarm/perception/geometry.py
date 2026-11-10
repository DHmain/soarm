# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Pure RGB-D geometry: no simulator object IDs, poses, or segmentation access."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from dataclasses import dataclass
import math
import cv2
import numpy as np

# === 자료형/동작 묶음: PerceptionRejected; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PerceptionRejected(RuntimeError):
    """Missing or inconsistent visual measurements; never fall back to truth."""

# === 자료형/동작 묶음: RGBDFrame; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
@dataclass(frozen=True)
class RGBDFrame:
    # 필드 rgb: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    rgb: np.ndarray
    # 필드 depth: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    depth: np.ndarray
    # 필드 camera_to_world: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    camera_to_world: np.ndarray
    # 필드 focal_px: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    focal_px: float
    # 필드 camera: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    camera: str
    # 필드 timestamp: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    timestamp: float

    # === 처리 단위: __post_init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __post_init__(self):
        # --- 조건 분기: self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.depth.shape != self.rgb.shape[:2]를 만족할 때 아래 블록을 실행합니다. ---
        if self.rgb.ndim!=3 or self.rgb.shape[2]!=3 or self.depth.shape!=self.rgb.shape[:2]:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('RGB/depth dimensions must agree')
        # 값 준비/갱신: np, self → T. 다음 사용: if T.shape != (4, 4) or not np.isfinite(T).all() or (not np.allclose(T[3], [0, 0, 0, 1])): 에 전달됩니다.
        T=np.asarray(self.camera_to_world)
        # --- 조건 분기: T.shape != (4, 4) or not np.isfinite(T).all() or (not np.allclose(T[3], [0, 0, 0, 1]))를 만족할 때 아래 블록을 실행합니다. ---
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid calibrated camera transform')
        # --- 조건 분기: not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-06) or np.linalg.det(T[:3, :3]) < 0를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: T[:3, :3].T 와 T[:3, :3] → 행렬 곱을 계산합니다.
        if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or np.linalg.det(T[:3,:3])<0:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Camera rotation must be right-handed orthonormal')
        # --- 반복 처리: ['rgb', 'depth', 'camera_to_world']에서 항목을 하나씩 받아 name에 넣습니다. ---
        for name in ['rgb','depth','camera_to_world']:
            # 값 준비/갱신: getattr, name, np, self → value. 다음 사용: object.__setattr__(self, name, value) 에 전달됩니다.
            value=np.array(getattr(self,name),copy=True);value.flags.writeable=False
            object.__setattr__(self,name,value)
        # --- 조건 분기: not np.isfinite(self.timestamp)를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(self.timestamp):raise ValueError('Invalid frame timestamp')
        # --- 조건 분기: not np.isfinite(self.focal_px) or self.focal_px <= 0를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(self.focal_px) or self.focal_px<=0:raise ValueError('Invalid focal length')

    # === 처리 단위: unproject ===
    # 입력: self, pixels, depth (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, tests/test_perception_geometry.py
    # 영상 → 세계 좌표: pixels는 (u,v) 픽셀 목록, depth는 각 픽셀의 광축 깊이(m)입니다.
    # 화면 중심 (w-1)/2,(h-1)/2를 빼고 깊이/초점거리로 배율을 바꿉니다.
    # 카메라 좌표에서 Y는 영상 아래쪽과 반대, 전방은 -Z이므로 Y와 깊이에 음수를 붙입니다.
    # 이렇게 얻은 local을 외부 보정 행렬의 회전으로 돌린 뒤 평행이동을 더하여 세계 좌표를 반환합니다.
    def unproject(self, pixels, depth):
        # 값 준비/갱신: self → (h, w). 다음 사용: local = np.column_stack([(uv[:, 0] - (w - 1) / 2) * z / self.focal_px, -(uv[:, 1] - (h - 1) / 2) * z / self.focal_px, -z]) 에 전달됩니다.
        h,w=self.depth.shape
        # 값 준비/갱신: float, np, pixels → uv. 다음 사용: if uv.ndim != 2 or uv.shape[1] != 2 or z.shape != (len(uv),): 에 전달됩니다.
        uv=np.asarray(pixels,dtype=float);z=np.asarray(depth,dtype=float)
        # --- 조건 분기: uv.ndim != 2 or uv.shape[1] != 2 or z.shape != (len(uv),)를 만족할 때 아래 블록을 실행합니다. ---
        if uv.ndim!=2 or uv.shape[1]!=2 or z.shape!=(len(uv),):raise ValueError('Invalid pixel/depth vector shape')
        # --- 조건 분기: not (np.isfinite(z).all() and np.all(z > 0))를 만족할 때 아래 블록을 실행합니다. ---
        if not (np.isfinite(z).all() and np.all(z>0)):raise PerceptionRejected('Invalid optical depth')
        # 값 준비/갱신: h, np, self, uv, w, z → local. 다음 사용: return local @ self.camera_to_world[:3, :3].T + self.camera_to_world[:3, 3] 에 전달됩니다.
        # 계산 순서: h 와 1 → 뺍니다.
        # 계산 순서: h - 1 와 2 → 나눕니다.
        # 계산 순서: uv[:, 1] 와 (h - 1) / 2 → 뺍니다.
        # 계산 순서: -(uv[:, 1] - (h - 1) / 2) 와 z → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -(uv[:, 1] - (h - 1) / 2) * z 와 self.focal_px → 나눕니다.
        # 계산 순서: w 와 1 → 뺍니다.
        # 계산 순서: w - 1 와 2 → 나눕니다.
        # 계산 순서: uv[:, 0] 와 (w - 1) / 2 → 뺍니다.
        # 계산 순서: uv[:, 0] - (w - 1) / 2 와 z → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: (uv[:, 0] - (w - 1) / 2) * z 와 self.focal_px → 나눕니다.
        local=np.column_stack([(uv[:,0]-(w-1)/2)*z/self.focal_px,
                              -(uv[:,1]-(h-1)/2)*z/self.focal_px,-z])
        # --- 결과 반환: local @ self.camera_to_world[:3, :3].T + self.camera_to_world[:3, 3]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: local 와 self.camera_to_world[:3, :3].T → 행렬 곱을 계산합니다.
        # 계산 순서: local @ self.camera_to_world[:3, :3].T 와 self.camera_to_world[:3, 3] → 더합니다.
        return local@self.camera_to_world[:3,:3].T+self.camera_to_world[:3,3]


    # === 처리 단위: project ===
    # 입력: self, points_world (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/estimate_scene.py, tests/test_perception_geometry.py
    # 세계 → 영상 좌표: 세계 점에서 카메라 위치를 빼고 역회전하여 local을 얻습니다.
    # 광축 깊이 z=-local[:,2]가 양수인지 검사한 후 x/z,y/z에 초점거리를 곱하고 화면 중심을 더합니다.
    # 출력 (u,v)는 검출·시각화에서 영상 위치를 비교할 때 사용하는 픽셀 좌표입니다.
    def project(self, points_world):
        # 값 준비/갱신: float, np, points_world → points. 다음 사용: if points.ndim != 2 or points.shape[1] != 3 or (not np.isfinite(points).all()): 에 전달됩니다.
        points=np.asarray(points_world,dtype=float)
        # --- 조건 분기: points.ndim != 2 or points.shape[1] != 3 or (not np.isfinite(points).all())를 만족할 때 아래 블록을 실행합니다. ---
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid world points')
        # 값 준비/갱신: points, self → local. 다음 사용: z = -local[:, 2] 에 전달됩니다.
        # 계산 순서: points 와 self.camera_to_world[:3, 3] → 뺍니다.
        # 계산 순서: points - self.camera_to_world[:3, 3] 와 self.camera_to_world[:3, :3] → 행렬 곱을 계산합니다.
        local=(points-self.camera_to_world[:3,3])@self.camera_to_world[:3,:3]
        # 값 준비/갱신: local → z. 다음 사용: if np.any(z <= 0): 에 전달됩니다.
        z=-local[:,2]
        # --- 조건 분기: np.any(z <= 0)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(z<=0):raise PerceptionRejected('Point is behind the camera')
        # 값 준비/갱신: self → (h, w). 다음 사용: return np.column_stack([self.focal_px * local[:, 0] / z + (w - 1) / 2, -self.focal_px * local[:, 1] / z + (h - 1) / 2]) 에 전달됩니다.
        h,w=self.depth.shape
        # --- 결과 반환: np.column_stack([self.focal_px * local[:, 0] / z + (w - 1) / 2, -self.focal_px * local[:, 1] / z + (h - 1) / 2])를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: h 와 1 → 뺍니다.
        # 계산 순서: h - 1 와 2 → 나눕니다.
        # 계산 순서: -self.focal_px 와 local[:, 1] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -self.focal_px * local[:, 1] 와 z → 나눕니다.
        # 계산 순서: -self.focal_px * local[:, 1] / z 와 (h - 1) / 2 → 더합니다.
        # 계산 순서: w 와 1 → 뺍니다.
        # 계산 순서: w - 1 와 2 → 나눕니다.
        # 계산 순서: self.focal_px 와 local[:, 0] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.focal_px * local[:, 0] 와 z → 나눕니다.
        # 계산 순서: self.focal_px * local[:, 0] / z 와 (w - 1) / 2 → 더합니다.
        return np.column_stack([self.focal_px*local[:,0]/z+(w-1)/2,
                                -self.focal_px*local[:,1]/z+(h-1)/2])

# === 자료형/동작 묶음: Detection; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
@dataclass(frozen=True)
class Detection:
    # 필드 label: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    label: str
    # 필드 xyxy: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    xyxy: tuple
    # 필드 confidence: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    confidence: float | None
    # 필드 source: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    source: str

# === 자료형/동작 묶음: GeometryConfig; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
@dataclass(frozen=True)
class GeometryConfig:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → cube_size. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    cube_size: float=.025
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → box_outer_size. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    box_outer_size: float=.086
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → box_inner_size. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    box_inner_size: float=.074
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → box_wall_height. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    box_wall_height: float=.018
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → clearance. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    clearance: float=.003
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → localization_margin. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    localization_margin: float=.004
    # 값 준비/갱신: np → yaw_margin_rad. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    yaw_margin_rad: float=np.deg2rad(5.)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → confidence_threshold. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    confidence_threshold: float=.25
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → min_pixels. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    min_pixels: int=12

    # === 처리 단위: __post_init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __post_init__(self):
        # 값 준비/갱신: self → values. 다음 사용: if not np.isfinite(values).all(): 에 전달됩니다.
        values=[self.cube_size,self.box_outer_size,self.box_inner_size,self.box_wall_height,
                self.clearance,self.localization_margin,self.yaw_margin_rad,self.confidence_threshold]
        # --- 조건 분기: not np.isfinite(values).all()를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(values).all():raise ValueError('Geometry configuration must be finite')
        # --- 조건 분기: not (self.cube_size > 0 and self.box_outer_size > self.box_inner_size > 0 and (self.box_wall_height > 0))를 만족할 때 아래 블록을 실행합니다. ---
        if not (self.cube_size>0 and self.box_outer_size>self.box_inner_size>0 and self.box_wall_height>0):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid known object/container dimensions')
        # --- 조건 분기: self.clearance < 0 or self.localization_margin < 0 or (not 0 <= self.yaw_margin_rad < np.pi / 4)를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.pi 와 4 → 나눕니다.
        if self.clearance<0 or self.localization_margin<0 or not 0<=self.yaw_margin_rad<np.pi/4:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid geometry safety margins')
        # --- 조건 분기: not 0 < self.confidence_threshold < 1 or self.min_pixels < 6를 만족할 때 아래 블록을 실행합니다. ---
        if not 0<self.confidence_threshold<1 or self.min_pixels<6:raise ValueError('Invalid detection support threshold')


# === 처리 단위: square_yaw ===
# 입력: angle
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, src/soarm/perception/validate_positions.py, tests/test_perception_geometry.py
# 정사각형은 90도 회전마다 같은 형상입니다. π/4를 더한 각도를 π/2로 나눈 나머지에서 π/4를 빼어 [-π/4, π/4)로 맞춥니다.
def square_yaw(angle):
    # --- 결과 반환: (float(angle) + math.pi / 4) % (math.pi / 2) - math.pi / 4를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 계산 순서: math.pi 와 4 → 나눕니다.
    # 계산 순서: math.pi 와 2 → 나눕니다.
    # 계산 순서: math.pi 와 4 → 나눕니다.
    # 계산 순서: float(angle) 와 math.pi / 4 → 더합니다.
    # 계산 순서: float(angle) + math.pi / 4 와 math.pi / 2 → 나머지를 구합니다.
    # 계산 순서: (float(angle) + math.pi / 4) % (math.pi / 2) 와 math.pi / 4 → 뺍니다.
    return (float(angle)+math.pi/4)%(math.pi/2)-math.pi/4


# === 처리 단위: rectangle ===
# 입력: points
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/estimate_scene.py, src/soarm/perception/geometry.py, src/soarm/perception/validate_positions.py
# 입력 points의 XY를 mm로 바꾸어 OpenCV 최소 회전 사각형의 방향을 구합니다.
# yaw 기준으로 점들을 회전 정렬한 뒤 1%/99% 분위수로 극단값 영향을 줄입니다.
# 반환 순서: 세계 XY 중심, 두 변 길이, 정규화 yaw, 회전행렬 R. 이 값들은 상자 테두리 피팅의 초기값입니다.
def rectangle(points):
    # --- 조건 분기: len(points) < 6를 만족할 때 아래 블록을 실행합니다. ---
    if len(points)<6:raise PerceptionRejected('Too few surface points for footprint')
    # 값 준비/갱신: cv2, np, points → ((_, _), (w, h), angle). 다음 사용: yaw = square_yaw(np.deg2rad(angle)) 에 전달됩니다.
    # 계산 순서: np.asarray(points[:, :2]) 와 1000 → 곱합니다 (배열이면 원소별 곱).
    (_, _),(w,h),angle=cv2.minAreaRect((np.asarray(points[:,:2])*1000).astype(np.float32))
    # 값 준비/갱신: angle, np, square_yaw → yaw. 다음 사용: R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) 에 전달됩니다.
    yaw=square_yaw(np.deg2rad(angle))
    # 값 준비/갱신: np, yaw → R. 다음 사용: coordinates = points[:, :2] @ R 에 전달됩니다.
    R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    # 값 준비/갱신: R, points → coordinates. 다음 사용: low, high = np.quantile(coordinates, [0.01, 0.99], axis=0) 에 전달됩니다.
    # 계산 순서: points[:, :2] 와 R → 행렬 곱을 계산합니다.
    coordinates=points[:,:2]@R
    # 값 준비/갱신: coordinates, np → (low, high). 다음 사용: return ((low + high) / 2 @ R.T, high - low, yaw, R) 에 전달됩니다.
    low,high=np.quantile(coordinates,[.01,.99],axis=0)
    # --- 결과 반환: ((low + high) / 2 @ R.T, high - low, yaw, R)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 계산 순서: high 와 low → 뺍니다.
    # 계산 순서: low 와 high → 더합니다.
    # 계산 순서: low + high 와 2 → 나눕니다.
    # 계산 순서: (low + high) / 2 와 R.T → 행렬 곱을 계산합니다.
    return ((low+high)/2)@R.T,high-low,yaw,R


# === 처리 단위: highest_supported_plane ===
# 입력: points
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, tests/test_perception_geometry.py
# 입력 점의 Z를 0.5mm 단위 구간으로 묶고 각 구간의 점 개수를 셉니다.
# 최소 6개 또는 전체 2.5% 이상 점이 모인 구간만 남기고, 가장 높은 구간의 Z 중앙값을 반환합니다.
# 팔에 가린 소수의 색상 픽셀 깊이가 상자 윗면 추정에 섞이는 것을 줄이는 필터입니다.
def highest_supported_plane(points):
    # Reject sparse antialiased blue pixels whose depth belongs to an occluding arm.
    # 값 준비/갱신: points → z. 다음 사용: bins = np.round(z / 0.0005).astype(np.int64) 에 전달됩니다.
    z=points[:,2]
    # 값 준비/갱신: np, z → bins. 다음 사용: levels, counts = np.unique(bins, return_counts=True) 에 전달됩니다.
    # 계산 순서: z 와 0.0005 → 나눕니다.
    bins=np.round(z/.0005).astype(np.int64)
    # 값 준비/갱신: bins, np → (levels, counts). 다음 사용: accepted = levels[counts >= max(6, int(np.ceil(len(points) * 0.025)))] 에 전달됩니다.
    levels,counts=np.unique(bins,return_counts=True)
    # 값 준비/갱신: counts, int, len, levels, max, np, points → accepted. 다음 사용: if not len(accepted): 에 전달됩니다.
    # 계산 순서: len(points) 와 0.025 → 곱합니다 (배열이면 원소별 곱).
    accepted=levels[counts>=max(6,int(np.ceil(len(points)*.025)))]
    # --- 조건 분기: not len(accepted)를 만족할 때 아래 블록을 실행합니다. ---
    if not len(accepted):raise PerceptionRejected('No supported horizontal rim plane')
    # 값 준비/갱신: accepted → selected. 다음 사용: return float(np.median(z[bins == selected])) 에 전달됩니다.
    selected=accepted.max()
    # --- 결과 반환: float(np.median(z[bins == selected]))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return float(np.median(z[bins==selected]))


# === 처리 단위: fit_box_rim ===
# 입력: points, outer_size, inner_size
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, tests/test_perception_geometry.py
def fit_box_rim(points, outer_size, inner_size):
    """Fit a known square rim from visible bands, including partially occluded sides."""
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from scipy.optimize import least_squares
    # 값 준비/갱신: points, rectangle → (center, size, initial_yaw, _). 다음 사용: lower = np.r_[center - 0.03, -np.pi / 4 + 1e-07] 에 전달됩니다.
    center,size,initial_yaw,_=rectangle(points)
    # 값 준비/갱신: points → xy. 다음 사용: q = (xy - p[:2]) @ R 에 전달됩니다.
    xy=points[:,:2]
    # A rim has finite thickness. Fit its band center, not an occluded bbox center.
    # 값 준비/갱신: inner_size, outer_size → radius. 다음 사용: return np.max(np.abs(q), axis=1) - radius 에 전달됩니다.
    # 계산 순서: outer_size 와 inner_size → 더합니다.
    # 계산 순서: outer_size + inner_size 와 4 → 나눕니다.
    radius=(outer_size+inner_size)/4
    # === 처리 단위: residual ===
    # 입력: p
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def residual(p):
        # 값 준비/갱신: p → yaw. 다음 사용: R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) 에 전달됩니다.
        yaw=p[2]
        # 값 준비/갱신: np, yaw → R. 다음 사용: q = (xy - p[:2]) @ R 에 전달됩니다.
        R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        # 값 준비/갱신: R, p, xy → q. 다음 사용: return np.max(np.abs(q), axis=1) - radius 에 전달됩니다.
        # 계산 순서: xy 와 p[:2] → 뺍니다.
        # 계산 순서: xy - p[:2] 와 R → 행렬 곱을 계산합니다.
        q=(xy-p[:2])@R
        # --- 결과 반환: np.max(np.abs(q), axis=1) - radius를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: np.max(np.abs(q), axis=1) 와 radius → 뺍니다.
        return np.max(np.abs(q),axis=1)-radius
    # 값 준비/갱신: center, np → lower. 다음 사용: fits = [least_squares(residual, np.r_[center, np.clip(yaw, lower[2], upper[2])], bounds=(lower, upper), loss='soft_l1', f_scale=0.0015, max_nfev=150) for yaw… 에 전달됩니다.
    # 계산 순서: -np.pi 와 4 → 나눕니다.
    # 계산 순서: -np.pi / 4 와 1e-07 → 더합니다.
    # 계산 순서: center 와 0.03 → 뺍니다.
    lower=np.r_[center-.03,-np.pi/4+1e-7]
    # 값 준비/갱신: center, np → upper. 다음 사용: fits = [least_squares(residual, np.r_[center, np.clip(yaw, lower[2], upper[2])], bounds=(lower, upper), loss='soft_l1', f_scale=0.0015, max_nfev=150) for yaw… 에 전달됩니다.
    # 계산 순서: np.pi 와 4 → 나눕니다.
    # 계산 순서: np.pi / 4 와 1e-07 → 뺍니다.
    # 계산 순서: center 와 0.03 → 더합니다.
    upper=np.r_[center+.03,np.pi/4-1e-7]
    # 값 준비/갱신: initial_yaw → seeds. 다음 사용: fits = [least_squares(residual, np.r_[center, np.clip(yaw, lower[2], upper[2])], bounds=(lower, upper), loss='soft_l1', f_scale=0.0015, max_nfev=150) for yaw… 에 전달됩니다.
    seeds=[initial_yaw,0.,-.3,.3]
    # 값 준비/갱신: center, least_squares, lower, np, residual, seeds, upper, yaw → fits. 다음 사용: fit = min(fits, key=lambda f: np.mean(np.minimum(np.abs(f.fun), 0.01) ** 2)) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. seeds에서 값을 꺼내 yaw에 대입합니다.
    #   마지막: least_squares(residual, np.r_[center, np.clip(yaw, lower[2], upper[2])], bounds=(lower, upper), loss='soft_l1', f_scale=0.0015, max_nfev=150)를 계산하여 리스트에 순서대로 모읍니다.
    fits=[least_squares(residual,np.r_[center,np.clip(yaw,lower[2],upper[2])],
                        bounds=(lower,upper),loss='soft_l1',f_scale=.0015,max_nfev=150) for yaw in seeds]
    # 값 준비/갱신: f, fits, min, np → fit. 다음 사용: yaw = float(fit.x[2]) 에 전달됩니다.
    # 계산 순서: np.minimum(np.abs(f.fun), 0.01) 와 2 → 거듭제곱합니다.
    fit=min(fits,key=lambda f:np.mean(np.minimum(np.abs(f.fun),.01)**2))
    # 값 준비/갱신: fit, float → yaw. 다음 사용: return (fit.x[:2], spread, yaw, R, rms) 에 전달됩니다.
    yaw=float(fit.x[2]);R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    # 값 준비/갱신: R, fit, xy → q. 다음 사용: nx = np.count_nonzero(np.abs(q[:, 0]) > np.abs(q[:, 1])) 에 전달됩니다.
    # 계산 순서: xy 와 fit.x[:2] → 뺍니다.
    # 계산 순서: xy - fit.x[:2] 와 R → 행렬 곱을 계산합니다.
    q=(xy-fit.x[:2])@R
    # 값 준비/갱신: fit, float, np → rms. 다음 사용: if nx < 3 or ny < 3 or np.min(spread) < outer_size * 0.55 or (rms > 0.0035): 에 전달됩니다.
    # 계산 순서: fit.fun 와 2 → 거듭제곱합니다.
    rms=float(np.sqrt(np.mean(fit.fun**2)))
    # 값 준비/갱신: np, q → nx. 다음 사용: ny = len(q) - nx 에 전달됩니다.
    nx=np.count_nonzero(np.abs(q[:,0])>np.abs(q[:,1]))
    # 값 준비/갱신: len, nx, q → ny. 다음 사용: if nx < 3 or ny < 3 or np.min(spread) < outer_size * 0.55 or (rms > 0.0035): 에 전달됩니다.
    # 계산 순서: len(q) 와 nx → 뺍니다.
    ny=len(q)-nx
    # 값 준비/갱신: np, q → spread. 다음 사용: if nx < 3 or ny < 3 or np.min(spread) < outer_size * 0.55 or (rms > 0.0035): 에 전달됩니다.
    spread=np.ptp(q,axis=0)
    # --- 조건 분기: nx < 3 or ny < 3 or np.min(spread) < outer_size * 0.55 or (rms > 0.0035)를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: outer_size 와 0.55 → 곱합니다 (배열이면 원소별 곱).
    if nx<3 or ny<3 or np.min(spread)<outer_size*.55 or rms>.0035:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise PerceptionRejected(f'Insufficient independent rim sides or poor fit: rms={rms}, spread={spread.tolist()}')
    # --- 결과 반환: (fit.x[:2], spread, yaw, R, rms)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return fit.x[:2],spread,yaw,R,rms


# === 자료형/동작 묶음: PositionEstimator; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PositionEstimator:
    # === 처리 단위: __init__ ===
    # 입력: self, config (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,config=None):self.config=config or GeometryConfig()

    # === 처리 단위: surface ===
    # 입력: self, frame, detection (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, src/soarm/sim_to_real/adapted_teacher.py
    def surface(self,frame,detection):
        # 값 준비/갱신: self → c. 다음 사용: if detection.confidence is not None and detection.confidence < c.confidence_threshold: 에 전달됩니다.
        c=self.config
        # --- 조건 분기: detection.confidence is not None and (not np.isfinite(detection.confidence) or not 0 <= detection.confidence <= 1)를 만족할 때 아래 블록을 실행합니다. ---
        if detection.confidence is not None and (not np.isfinite(detection.confidence) or not 0<=detection.confidence<=1):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Invalid detector confidence')
        # --- 조건 분기: detection.confidence is not None and detection.confidence < c.confidence_threshold를 만족할 때 아래 블록을 실행합니다. ---
        if detection.confidence is not None and detection.confidence<c.confidence_threshold:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Low detector confidence')
        # 값 준비/갱신: frame → (h, w). 다음 사용: x1, y1 = np.minimum(np.ceil(box[2:]) + 2, [w, h]).astype(int) 에 전달됩니다.
        h,w=frame.depth.shape
        # 값 준비/갱신: detection, float, np → box. 다음 사용: if box.shape != (4,) or not np.isfinite(box).all(): 에 전달됩니다.
        box=np.asarray(detection.xyxy,dtype=float)
        # --- 조건 분기: box.shape != (4,) or not np.isfinite(box).all()를 만족할 때 아래 블록을 실행합니다. ---
        if box.shape!=(4,) or not np.isfinite(box).all():raise PerceptionRejected('Invalid detection rectangle')
        # --- 조건 분기: box[2] <= box[0] or box[3] <= box[1]를 만족할 때 아래 블록을 실행합니다. ---
        if box[2]<=box[0] or box[3]<=box[1]:raise PerceptionRejected('Empty detection rectangle')
        # 값 준비/갱신: box, int, np → (x0, y0). 다음 사용: if x1 <= x0 or y1 <= y0: 에 전달됩니다.
        # 계산 순서: np.floor(box[:2]) 와 2 → 뺍니다.
        x0,y0=np.maximum(np.floor(box[:2])-2,0).astype(int)
        # 값 준비/갱신: box, h, int, np, w → (x1, y1). 다음 사용: if x1 <= x0 or y1 <= y0: 에 전달됩니다.
        # 계산 순서: np.ceil(box[2:]) 와 2 → 더합니다.
        x1,y1=np.minimum(np.ceil(box[2:])+2,[w,h]).astype(int)
        # --- 조건 분기: x1 <= x0 or y1 <= y0를 만족할 때 아래 블록을 실행합니다. ---
        if x1<=x0 or y1<=y0:raise PerceptionRejected('Detection outside image')
        # 값 준비/갱신: float, frame, x0, x1, y0, y1 → rgb. 다음 사용: r, g, b = np.moveaxis(rgb, -1, 0) 에 전달됩니다.
        rgb=frame.rgb[y0:y1,x0:x1].astype(float)
        # 값 준비/갱신: np, rgb → (r, g, b). 다음 사용: mask = (r > 35) & (r > 1.7 * g) & (r > 1.7 * b) 에 전달됩니다.
        r,g,b=np.moveaxis(rgb,-1,0)
        # Explicit first-version simulation priors: red cube, blue container.
        # YOLO selects the ROI; RGB refines visible object support within it.
        # --- 조건 분기: detection.label == 'cube'를 만족할 때 아래 블록을 실행합니다. ---
        if detection.label=='cube':mask=(r>35)&(r>1.7*g)&(r>1.7*b)
        # --- 조건 분기: detection.label == 'box'를 만족할 때 아래 블록을 실행합니다. ---
        elif detection.label=='box':mask=(b>30)&(b>1.45*r)&(b>1.2*g)
        else:raise PerceptionRejected('Unsupported class')
        # 값 준비/갱신: frame, x0, x1, y0, y1 → depth. 다음 사용: mask &= np.isfinite(depth) & (depth > 0.01) & (depth < 3) 에 전달됩니다.
        depth=frame.depth[y0:y1,x0:x1]
        # 값 준비/갱신: depth, np → mask. 다음 사용: n, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8) 에 전달됩니다.
        mask &= np.isfinite(depth)&(depth>.01)&(depth<3)
        # 값 준비/갱신: cv2, mask, np → (n, components, stats, _). 다음 사용: if n <= 1: 에 전달됩니다.
        n,components,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        # --- 조건 분기: n <= 1를 만족할 때 아래 블록을 실행합니다. ---
        if n<=1:raise PerceptionRejected('No RGB-D object support inside detector ROI')
        # 값 준비/갱신: cv2, np, stats → component. 다음 사용: mask = components == component 에 전달됩니다.
        # 계산 순서: 1 와 np.argmax(stats[1:, cv2.CC_STAT_AREA]) → 더합니다.
        component=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        # --- 조건 분기: detection.label == 'cube'를 만족할 때 아래 블록을 실행합니다. ---
        if detection.label=="cube":
            # 값 준비/갱신: component, components → mask. 다음 사용: ys, xs = np.where(mask) 에 전달됩니다.
            mask=components==component
        else:
            # Occlusion can split the rim into disconnected blue components.
            # Keep each visible component instead of discarding all but one wall.
            # 값 준비/갱신: cv2, i, n, range, stats → valid_ids. 다음 사용: mask = np.isin(components, valid_ids) 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. range(1, n)에서 값을 꺼내 i에 대입합니다.
            #      stats[i, cv2.CC_STAT_AREA] >= 2가 참인 항목만 남깁니다.
            #   마지막: i를 계산하여 리스트에 순서대로 모읍니다.
            valid_ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=2]
            # 값 준비/갱신: components, np, valid_ids → mask. 다음 사용: ys, xs = np.where(mask) 에 전달됩니다.
            mask=np.isin(components,valid_ids)
        # 값 준비/갱신: mask, np → (ys, xs). 다음 사용: if len(xs) < c.min_pixels: 에 전달됩니다.
        ys,xs=np.where(mask)
        # --- 조건 분기: len(xs) < c.min_pixels를 만족할 때 아래 블록을 실행합니다. ---
        if len(xs)<c.min_pixels:raise PerceptionRejected('Too few visible object pixels')
        # 값 준비/갱신: depth, frame, np, x0, xs, y0, ys → points. 다음 사용: return (points, len(xs)) 에 전달됩니다.
        # 계산 순서: ys 와 y0 → 더합니다.
        # 계산 순서: xs 와 x0 → 더합니다.
        points=frame.unproject(np.column_stack([xs+x0,ys+y0]),depth[ys,xs])
        # --- 결과 반환: (points, len(xs))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return points,len(xs)

    # === 처리 단위: object ===
    # 입력: self, frame, detection (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_control_headless.py, src/soarm/perception/geometry.py, tests/test_hardware_replay.py, tests/test_reference_recording.py, tests/test_teleop_pipeline.py
    def object(self,frame,detection):
        # 값 준비/갱신: self → c. 다음 사용: cloud = points[(points[:, 2] > top - c.cube_size - 0.001) & (points[:, 2] < top + 0.001)] 에 전달됩니다.
        c=self.config;points,pixels=self.surface(frame,detection)
        # 값 준비/갱신: detection, float, highest_supported_plane, np, points → top. 다음 사용: cloud = points[(points[:, 2] > top - c.cube_size - 0.001) & (points[:, 2] < top + 0.001)] 에 전달됩니다.
        top=float(np.quantile(points[:,2],.90)) if detection.label=="cube" else highest_supported_plane(points)
        # --- 조건 분기: detection.label == 'cube'를 만족할 때 아래 블록을 실행합니다. ---
        if detection.label=='cube':
            # Retain the visible top and sides; cube prior bounds vertical extent.
            # 값 준비/갱신: c, points, top → cloud. 다음 사용: center, size, yaw, R = rectangle(cloud) 에 전달됩니다.
            # 계산 순서: top 와 0.001 → 더합니다.
            # 계산 순서: top 와 c.cube_size → 뺍니다.
            # 계산 순서: top - c.cube_size 와 0.001 → 뺍니다.
            cloud=points[(points[:,2]>top-c.cube_size-.001)&(points[:,2]<top+.001)]
            # 값 준비/갱신: cloud, rectangle → (center, size, yaw, R). 다음 사용: if np.min(size) < c.cube_size * 0.65 or np.max(size) > c.cube_size * 1.3: 에 전달됩니다.
            center,size,yaw,R=rectangle(cloud)
            # --- 조건 분기: np.min(size) < c.cube_size * 0.65 or np.max(size) > c.cube_size * 1.3를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: c.cube_size 와 1.3 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: c.cube_size 와 0.65 → 곱합니다 (배열이면 원소별 곱).
            if np.min(size)<c.cube_size*.65 or np.max(size)>c.cube_size*1.3:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise PerceptionRejected(f'Cube footprint inconsistent or occluded: {size.tolist()}')
            # 값 준비/갱신: c, center, np, top → pos. 다음 사용: return {'class': 'cube', 'center_world': pos.tolist(), 'grasp_center_world': pos.tolist(), 'yaw_rad': yaw, 'top_z_m': top, 'observed_footprint_m': size.tolis… 에 전달됩니다.
            # 계산 순서: c.cube_size 와 2 → 나눕니다.
            # 계산 순서: top 와 c.cube_size / 2 → 뺍니다.
            pos=np.r_[center,top-c.cube_size/2]
            # --- 결과 반환: {'class': 'cube', 'center_world': pos.tolist(), 'grasp_center_world': pos.tolist(), 'yaw_rad': yaw, 'top_z_m': top, 'observed_footprint_m': size.tolist(), 'visible_pixels': pixe…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return {'class':'cube','center_world':pos.tolist(),'grasp_center_world':pos.tolist(),
                    'yaw_rad':yaw,'top_z_m':top,'observed_footprint_m':size.tolist(),
                    'visible_pixels':pixels,'detector_confidence':detection.confidence}
        # A box bbox center may be on empty interior. Fit actual blue rim points.
        # 값 준비/갱신: np, points, top → rim. 다음 사용: center, size, yaw, R, rim_rms = fit_box_rim(rim, c.box_outer_size, c.box_inner_size) 에 전달됩니다.
        # 계산 순서: points[:, 2] 와 top → 뺍니다.
        rim=points[np.abs(points[:,2]-top)<.0008]
        # 값 준비/갱신: c, fit_box_rim, rim → (center, size, yaw, R, rim_rms). 다음 사용: if np.min(size) < c.box_outer_size * 0.7 or np.max(size) > c.box_outer_size * 1.2: 에 전달됩니다.
        center,size,yaw,R,rim_rms=fit_box_rim(rim,c.box_outer_size,c.box_inner_size)
        # --- 조건 분기: np.min(size) < c.box_outer_size * 0.7 or np.max(size) > c.box_outer_size * 1.2를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: c.box_outer_size 와 1.2 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: c.box_outer_size 와 0.7 → 곱합니다 (배열이면 원소별 곱).
        if np.min(size)<c.box_outer_size*.7 or np.max(size)>c.box_outer_size*1.2:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected(f'Box rim incomplete or inconsistent: {size.tolist()}')
        # 값 준비/갱신: c, top → floor_z. 다음 사용: return {'class': 'box', 'center_world': [float(center[0]), float(center[1]), floor_z], 'yaw_rad': yaw, 'rim_z_m': top, 'floor_z_m': floor_z, 'inner_polygon_w… 에 전달됩니다.
        # 계산 순서: top 와 c.box_wall_height → 뺍니다.
        floor_z=top-c.box_wall_height
        # 값 준비/갱신: c → half. 다음 사용: inner = corners * half @ R.T + center 에 전달됩니다.
        # 계산 순서: c.box_inner_size 와 2 → 나눕니다.
        half=c.box_inner_size/2
        # 값 준비/갱신: np → corners. 다음 사용: inner = corners * half @ R.T + center 에 전달됩니다.
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        # 값 준비/갱신: R, center, corners, half → inner. 다음 사용: return {'class': 'box', 'center_world': [float(center[0]), float(center[1]), floor_z], 'yaw_rad': yaw, 'rim_z_m': top, 'floor_z_m': floor_z, 'inner_polygon_w… 에 전달됩니다.
        # 계산 순서: corners 와 half → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: corners * half 와 R.T → 행렬 곱을 계산합니다.
        # 계산 순서: corners * half @ R.T 와 center → 더합니다.
        inner=corners*half@R.T+center
        # Conservative for arbitrary cube yaw: use its circumscribed XY radius.
        # 값 준비/갱신: c, half, np → safe_half. 다음 사용: if safe_half <= 0: 에 전달됩니다.
        # 계산 순서: np.cos(c.yaw_margin_rad) 와 np.sin(c.yaw_margin_rad) → 더합니다.
        # 계산 순서: c.cube_size 와 np.sqrt(2) → 나눕니다.
        # 계산 순서: half 와 c.cube_size / np.sqrt(2) → 뺍니다.
        # 계산 순서: half - c.cube_size / np.sqrt(2) 와 c.clearance → 뺍니다.
        # 계산 순서: half - c.cube_size / np.sqrt(2) - c.clearance 와 c.localization_margin → 뺍니다.
        # 계산 순서: half - c.cube_size / np.sqrt(2) - c.clearance - c.localization_margin 와 np.cos(c.yaw_margin_rad) + np.sin(c.yaw_margin_rad) → 나눕니다.
        safe_half=(half-c.cube_size/np.sqrt(2)-c.clearance-c.localization_margin)/(np.cos(c.yaw_margin_rad)+np.sin(c.yaw_margin_rad))
        # --- 조건 분기: safe_half <= 0를 만족할 때 아래 블록을 실행합니다. ---
        if safe_half<=0:raise PerceptionRejected('Cube does not fit inside the container with clearance')
        # 값 준비/갱신: R, center, corners, safe_half → safe. 다음 사용: return {'class': 'box', 'center_world': [float(center[0]), float(center[1]), floor_z], 'yaw_rad': yaw, 'rim_z_m': top, 'floor_z_m': floor_z, 'inner_polygon_w… 에 전달됩니다.
        # 계산 순서: corners 와 safe_half → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: corners * safe_half 와 R.T → 행렬 곱을 계산합니다.
        # 계산 순서: corners * safe_half @ R.T 와 center → 더합니다.
        safe=corners*safe_half@R.T+center
        # --- 결과 반환: {'class': 'box', 'center_world': [float(center[0]), float(center[1]), floor_z], 'yaw_rad': yaw, 'rim_z_m': top, 'floor_z_m': floor_z, 'inner_polygon_world_xy': inner.tolist(), '…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: c.cube_size 와 2 → 나눕니다.
        # 계산 순서: top 와 c.cube_size / 2 → 더합니다.
        # 계산 순서: top + c.cube_size / 2 와 c.clearance → 더합니다.
        # 계산 순서: c.cube_size 와 2 → 나눕니다.
        # 계산 순서: floor_z 와 c.cube_size / 2 → 더합니다.
        return {'class':'box','center_world':[float(center[0]),float(center[1]),floor_z],
                'yaw_rad':yaw,'rim_z_m':top,'floor_z_m':floor_z,
                'inner_polygon_world_xy':inner.tolist(),'safe_center_polygon_world_xy':safe.tolist(),
                'safety_margins':{'clearance_m':c.clearance,'localization_budget_m':c.localization_margin,'yaw_budget_rad':c.yaw_margin_rad},
                'place_cube_center_world':[float(center[0]),float(center[1]),floor_z+c.cube_size/2],
                'transport_cube_center_min_z_m':top+c.cube_size/2+c.clearance,
                'observed_footprint_m':size.tolist(),'visible_pixels':pixels,'rim_fit_rms_m':rim_rms,
                'detector_confidence':detection.confidence}

    # === 처리 단위: estimate ===
    # 입력: self, frame, detections (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, tests/test_perception_geometry.py
    def estimate(self,frame,detections):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → poses. 다음 사용: if detection.label not in poses or pose['visible_pixels'] > poses[detection.label]['visible_pixels']: 에 전달됩니다.
        poses={};rejected=[]
        # --- 반복 처리: detections에서 항목을 하나씩 받아 detection에 넣습니다. ---
        for detection in detections:
            # --- 조건 분기: frame.camera == 'wrist' and detection.label == 'box'를 만족할 때 아래 블록을 실행합니다. ---
            if frame.camera=='wrist' and detection.label=='box':continue
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: detection, frame, self → pose. 다음 사용: if detection.label not in poses or pose['visible_pixels'] > poses[detection.label]['visible_pixels']: 에 전달됩니다.
                pose=self.object(frame,detection)
                # --- 조건 분기: detection.label not in poses or pose['visible_pixels'] > poses[detection.label]['visible_pixels']를 만족할 때 아래 블록을 실행합니다. ---
                if detection.label not in poses or pose['visible_pixels']>poses[detection.label]['visible_pixels']:
                    # 값 준비/갱신: pose → poses[detection.label]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    poses[detection.label]=pose
            except PerceptionRejected as error:
                rejected.append({'class':detection.label,'reason':str(error)})
        # --- 결과 반환: {'camera': frame.camera, 'timestamp': frame.timestamp, 'frame': 'mujoco_world', 'poses': poses, 'rejected': rejected, 'input_mode': 'RGB-D + YOLO ROI + known shape/color priors'…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return {'camera':frame.camera,'timestamp':frame.timestamp,'frame':'mujoco_world',
                'poses':poses,'rejected':rejected,'input_mode':'RGB-D + YOLO ROI + known shape/color priors',
                'status':'valid' if ('cube' in poses and (frame.camera=='wrist' or 'box' in poses)) else 'incomplete'}
