"""
Camera pose representation and computation.

Handles exterior orientation (EO) parameters:
- Position (X, Y, Z) in world coordinates
- Orientation (rotation matrix R or angles ω, φ, κ)

Implements pose estimation algorithms:
- PnP (Perspective-n-Point)
- Relative pose from essential matrix
- Triangulation
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from scipy.spatial.transform import Rotation
import cv2


@dataclass
class Pose:
    """
    Camera pose: position and orientation in world coordinates.
    
    The pose represents transformation from world to camera coordinates:
    X_cam = R @ X_world + t
    """
    
    R: np.ndarray  # 3x3 rotation matrix (world -> camera)
    t: np.ndarray  # 3 translation vector (camera center in world coords)
    
    def __post_init__(self):
        # Ensure proper shapes
        self.R = np.array(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.array(self.t, dtype=np.float64).reshape(3)
        
        # Ensure R is orthonormal
        U, S, Vt = np.linalg.svd(self.R)
        self.R = U @ Vt
    
    @property
    def C(self) -> np.ndarray:
        """Camera center in world coordinates (position)."""
        return -self.R.T @ self.t
    
    @C.setter
    def C(self, value: np.ndarray):
        """Set camera center, updating translation."""
        self.t = -self.R @ np.array(value)
    
    @classmethod
    def from_euler_angles(cls, omega: float, phi: float, kappa: float,
                          position: np.ndarray) -> 'Pose':
        """
        Create pose from Euler angles (ω, φ, κ) and position.
        
        Angles in radians:
        - ω (omega): rotation about X (roll)
        - φ (phi): rotation about Y (pitch)
        - κ (kappa): rotation about Z (yaw/heading)
        
        Rotation order: Z-Y-X (kappa, phi, omega)
        """
        # Create rotation: R = Rz(kappa) @ Ry(phi) @ Rx(omega)
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(omega), -np.sin(omega)],
            [0, np.sin(omega), np.cos(omega)]
        ])
        
        Ry = np.array([
            [np.cos(phi), 0, np.sin(phi)],
            [0, 1, 0],
            [-np.sin(phi), 0, np.cos(phi)]
        ])
        
        Rz = np.array([
            [np.cos(kappa), -np.sin(kappa), 0],
            [np.sin(kappa), np.cos(kappa), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        
        return cls(R=R, t=-R @ np.array(position))
    
    def to_euler_angles(self) -> Tuple[float, float, float]:
        """Extract Euler angles (ω, φ, κ) from rotation matrix."""
        # Extract angles from rotation matrix
        # Using Z-Y-X convention
        if abs(self.R[2, 0]) < 0.9999:
            phi = np.arcsin(-self.R[2, 0])
            kappa = np.arctan2(self.R[1, 0], self.R[0, 0])
            omega = np.arctan2(self.R[2, 1], self.R[2, 2])
        else:
            # Gimbal lock
            phi = np.pi / 2 if self.R[2, 0] < 0 else -np.pi / 2
            kappa = 0
            omega = np.arctan2(-self.R[0, 1], self.R[1, 1])
        
        return omega, phi, kappa
    
    def transform_to_world(self, points_cam: np.ndarray) -> np.ndarray:
        """Transform points from camera to world coordinates."""
        return (self.R.T @ points_cam.T - self.R.T @ self.t.reshape(3, 1)).T
    
    def transform_to_camera(self, points_world: np.ndarray) -> np.ndarray:
        """Transform points from world to camera coordinates."""
        return (self.R @ points_world.T + self.t.reshape(3, 1)).T
    
    def inverse(self) -> 'Pose':
        """Return inverse pose (camera -> world transformation)."""
        return Pose(R=self.R.T, t=-self.R.T @ self.t)
    
    def compose(self, other: 'Pose') -> 'Pose':
        """Compose two poses: self @ other."""
        R_new = self.R @ other.R
        t_new = self.R @ other.t + self.t
        return Pose(R=R_new, t=t_new)


def compute_essential_matrix(points1: np.ndarray, points2: np.ndarray,
                             K: np.ndarray) -> np.ndarray:
    """
    Compute essential matrix from corresponding points.
    
    E = [t]× R (where [t]× is skew-symmetric matrix)
    
    Mathematical properties:
    - det(E) = 0
    - E has 5 DOF (3 rotation + 3 translation - 1 scale)
    - Epipolar constraint: x2^T @ E @ x1 = 0
    """
    # Normalize points using K^-1
    K_inv = np.linalg.inv(K)
    
    pts1_norm = (K_inv @ np.column_stack([points1, np.ones(len(points1))]).T).T
    pts2_norm = (K_inv @ np.column_stack([points2, np.ones(len(points2))]).T).T
    
    pts1_norm = pts1_norm[:, :2]
    pts2_norm = pts2_norm[:, :2]
    
    # Compute essential matrix using 5-point algorithm or 8-point
    if len(points1) >= 8:
        E, mask = cv2.findEssentialMat(
            pts1_norm, pts2_norm, 
            method=cv2.RANSAC, 
            prob=0.9999,
            threshold=1e-5
        )
    else:
        raise ValueError(f"Need at least 8 points, got {len(points1)}")
    
    return E, mask.ravel()


def decompose_essential_matrix(E: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Decompose essential matrix into 4 possible (R, t) combinations.
    
    E = U @ diag(1, 1, 0) @ Vt
    
    Four solutions:
    - R1 = U @ W @ Vt,  R2 = U @ Wt @ Vt
    - t1 = u3, t2 = -u3 (where u3 is 3rd column of U)
    """
    U, S, Vt = np.linalg.svd(E)
    
    # Ensure proper SVD (enforce E to have singular values [1, 1, 0])
    S = np.array([1, 1, 0])
    E_corrected = U @ np.diag(S) @ Vt
    
    U, _, Vt = np.linalg.svd(E_corrected)
    
    W = np.array([[0, -1, 0],
                  [1, 0, 0],
                  [0, 0, 1]])
    
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    
    # Ensure proper rotation (det = 1)
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
    
    t = U[:, 2]  # Third column of U
    
    # Four possible combinations
    solutions = [
        (R1, t),
        (R1, -t),
        (R2, t),
        (R2, -t)
    ]
    
    return solutions


def compute_relative_pose(points1: np.ndarray, points2: np.ndarray,
                          K: np.ndarray) -> Tuple[Pose, np.ndarray]:
    """
    Compute relative pose from two views using essential matrix.
    
    Returns:
        Pose: Relative pose (camera 1 -> camera 2)
        mask: Inlier mask
    """
    # Compute essential matrix
    E, mask = compute_essential_matrix(points1, points2, K)
    
    # Decompose E into 4 possible poses
    solutions = decompose_essential_matrix(E)
    
    # Select correct pose by checking cheirality (points in front of camera)
    best_count = 0
    best_pose = None
    
    for R, t in solutions:
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([R, t.reshape(3, 1)])
        
        # Triangulate some points and check depth
        count = 0
        for i in range(min(50, len(points1))):
            if mask[i]:
                X = triangulate_linear(points1[i], points2[i], K @ P1, K @ P2)
                # Check if point is in front of both cameras
                if X[2] > 0:  # In front of first camera
                    X2 = R @ X + t
                    if X2[2] > 0:  # In front of second camera
                        count += 1
        
        if count > best_count:
            best_count = count
            best_pose = Pose(R=R, t=t)
    
    return best_pose, mask


def triangulate_linear(pt1: np.ndarray, pt2: np.ndarray,
                       P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    """
    Linear triangulation from two views.
    
    Uses Direct Linear Transform (DLT):
    For point x in image 1 and x' in image 2:
    - x × (P @ X) = 0
    - x' × (P' @ X) = 0
    
    This gives 4 equations in 4 unknowns (homogeneous X).
    """
    # Build matrix A @ X = 0
    A = np.zeros((4, 4))
    
    x1, y1 = pt1
    x2, y2 = pt2
    
    A[0] = x1 * P1[2] - P1[0]
    A[1] = y1 * P1[2] - P1[1]
    A[2] = x2 * P2[2] - P2[0]
    A[3] = y2 * P2[2] - P2[1]
    
    # Solve using SVD
    _, _, Vt = np.linalg.svd(A)
    X_homogeneous = Vt[-1]
    
    # Dehomogenize
    X = X_homogeneous[:3] / X_homogeneous[3]
    
    return X


def triangulate_points(points1: np.ndarray, points2: np.ndarray,
                       pose1: Pose, pose2: Pose, K: np.ndarray) -> np.ndarray:
    """
    Triangulate 3D points from correspondences in two views.
    
    Args:
        points1: Nx2 array of image points in view 1
        points2: Nx2 array of corresponding points in view 2
        pose1: Pose of camera 1
        pose2: Pose of camera 2
        K: Intrinsic matrix
        
    Returns:
        Nx3 array of 3D world points
    """
    # Build projection matrices
    P1 = K @ np.hstack([pose1.R, pose1.t.reshape(3, 1)])
    P2 = K @ np.hstack([pose2.R, pose2.t.reshape(3, 1)])
    
    points_3d = []
    for pt1, pt2 in zip(points1, points2):
        X = triangulate_linear(pt1, pt2, P1, P2)
        points_3d.append(X)
    
    return np.array(points_3d)


def solve_pnp(object_points: np.ndarray, image_points: np.ndarray,
              K: np.ndarray, dist_coeffs: Optional[np.ndarray] = None) -> Tuple[Pose, np.ndarray]:
    """
    Solve Perspective-n-Point problem.
    
    Given 3D-2D correspondences, estimate camera pose.
    Uses RANSAC for robustness.
    
    Returns:
        Pose: Estimated camera pose
        inliers: Boolean mask of inliers
    """
    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)
    
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, image_points, K, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
        reprojectionError=3.0,
        confidence=0.9999,
        iterationsCount=1000
    )
    
    if not success:
        raise RuntimeError("PnP failed to converge")
    
    R, _ = cv2.Rodrigues(rvec)
    
    # OpenCV convention: t is camera position in world coordinates
    # Our convention: t is such that X_cam = R @ X_world + t
    # So we need to convert: t = -R @ C
    pose = Pose(R=R, t=tvec.ravel())
    
    return pose, inliers
