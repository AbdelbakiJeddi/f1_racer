from __future__ import annotations

import dataclasses
import math

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


def _get_pxr():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    return Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


@dataclasses.dataclass
class TrackConfig:
    track_type: str = "wavy_circle"  # "wavy_circle", "s_curve", "circuit", "slalom", "random", "organic", "f1"
    num_corners: int | None = None  # Control points / corners count for circuit mode
    radius: float = 10.0  # Mean radius for wavy circle / circuit (m)
    waves: int = 4  # Number of harmonic waves for wavy circle
    amplitude: float = 1.8  # Amplitude of waves (m)
    track_width: float = 1.2  # Distance between left and right boundary lines (m)
    line_thickness: float = 0.08  # Width of each boundary line stripe (m)
    length: float = 40.0  # Path length for open tracks (m)
    min_radius: float = 2.2  # Tightest corner radius for "f1" (m); the car is stable through it at 3 m/s
    lap_length: float = 45.0  # Target lap length for "f1" (m)
    clearance: float = 2.5  # Min centre-to-centre gap between non-adjacent track parts for "f1" (m)
    num_samples: int = 500  # Centerline discretization count
    ground_size: float = 80.0  # Ground plane size (m)
    line_color: tuple[float, float, float] = (1.0, 0.82, 0.0)  # Racing yellow
    line_emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_color: tuple[float, float, float] = (0.12, 0.12, 0.12)  # Dark grey asphalt
    ground_roughness: float = 0.85
    sun_azimuth_deg: float = 40.0
    sun_elevation_deg: float = 45.0
    dome_intensity: float = 250.0
    sun_intensity: float = 800.0
    seed: int | None = 42


class ProceduralTrack:
    """Generates procedural 2D paths and corresponding 3D USD mesh ribbons for path tracking."""

    def __init__(self, cfg: TrackConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.centerline: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.tangents: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.normals: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.left_line: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.right_line: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.is_closed: bool = False

        self._generate_path()

    def _generate_path(self):
        """Dispatches to the selected path generation strategy."""
        if self.cfg.track_type == "circuit":
            self._generate_circuit()
        elif self.cfg.track_type == "organic":
            self._generate_organic()
        elif self.cfg.track_type == "f1":
            self._generate_f1()
        elif self.cfg.track_type == "wavy_circle":
            self._generate_wavy_circle()
        elif self.cfg.track_type == "slalom":
            self._generate_slalom()
        elif self.cfg.track_type == "random":
            self._generate_random_spline()
        else:  # default s_curve
            self._generate_s_curves()

        self._compute_geometry()

    def _generate_wavy_circle(self):
        """Generates a smooth, closed wavy circle with harmonic oscillations."""
        self.is_closed = True
        theta = np.linspace(0.0, 2.0 * math.pi, self.cfg.num_samples, endpoint=False)

        n1 = self.cfg.waves
        a1 = self.cfg.amplitude
        phi1 = float(self.rng.uniform(0.0, 2.0 * math.pi))

        n2 = self.cfg.waves * 2
        a2 = self.cfg.amplitude * 0.3
        phi2 = float(self.rng.uniform(0.0, 2.0 * math.pi))

        r = self.cfg.radius + a1 * np.sin(n1 * theta + phi1) + a2 * np.sin(n2 * theta + phi2)
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        self.centerline = np.stack([x, y], axis=1)

    def _generate_s_curves(self):
        """Generates a straight start followed by alternating smooth S-curves."""
        self.is_closed = False
        num_pts = self.cfg.num_samples
        s = np.linspace(0, self.cfg.length, num_pts)

        freq1 = self.rng.uniform(0.08, 0.14)
        amp1 = self.rng.uniform(1.2, 3.2)
        freq2 = self.rng.uniform(0.18, 0.28)
        amp2 = self.rng.uniform(0.4, 1.2)

        ramp = np.clip((s - 3.0) / 4.0, 0.0, 1.0)
        y = ramp * (amp1 * np.sin(freq1 * s) + amp2 * np.sin(freq2 * s))
        x = s

        self.centerline = np.stack([x, y], axis=1)

    def _generate_slalom(self):
        """Generates a slalom sequence with varying frequency and gate offsets."""
        self.is_closed = False
        num_pts = self.cfg.num_samples
        s = np.linspace(0, self.cfg.length, num_pts)

        num_gates = self.rng.integers(4, 8)
        omega = (2.0 * math.pi * num_gates) / self.cfg.length
        amp = self.rng.uniform(1.0, 2.5)

        ramp = np.clip((s - 3.0) / 3.0, 0.0, 1.0)
        y = ramp * amp * np.sin(omega * s)
        x = s

        self.centerline = np.stack([x, y], axis=1)

    def _generate_circuit(self):
        """Generates an authentic asymmetric motorsport racetrack with variable straights, hairpins, and chicanes."""
        self.is_closed = True
        num_ctrl = max(6, self.cfg.num_corners) if self.cfg.num_corners is not None else self.rng.integers(10, 16)
        base_angles = np.linspace(0, 2 * math.pi, num_ctrl, endpoint=False)
        angle_jitter = self.rng.uniform(-0.35, 0.35, size=num_ctrl) * (2 * math.pi / num_ctrl)
        angles = np.sort(base_angles + angle_jitter)

        base_r = self.cfg.radius
        radii = self.rng.uniform(base_r * 0.7, base_r * 1.35, size=num_ctrl)

        aspect = float(self.rng.uniform(1.15, 1.45))
        rot = float(self.rng.uniform(0.0, math.pi))
        c, s = math.cos(rot), math.sin(rot)

        x_raw = radii * np.cos(angles)
        y_raw = radii * np.sin(angles)
        x_rot = (c * x_raw + s * y_raw) * aspect
        y_rot = -s * x_raw + c * y_raw
        x_ctrl = c * x_rot - s * y_rot
        y_ctrl = s * x_rot + c * y_rot

        from scipy.interpolate import splev, splprep

        ctrl_pts = [np.append(x_ctrl, x_ctrl[0]), np.append(y_ctrl, y_ctrl[0])]
        tck, _ = splprep(ctrl_pts, s=0, per=True, k=3)
        u_fine = np.linspace(0, 1, self.cfg.num_samples, endpoint=False)
        x_fine, y_fine = splev(u_fine, tck)

        self.centerline = np.stack([x_fine, y_fine], axis=1)

    def _generate_organic(self):
        """Generates an organic flowing loop using multi-octave non-repeating Fourier harmonics."""
        self.is_closed = True
        theta = np.linspace(0.0, 2.0 * math.pi, self.cfg.num_samples, endpoint=False)
        r = np.full_like(theta, self.cfg.radius)
        for k in range(1, 9):
            weight = self.cfg.amplitude * (1.0 / (k**0.85))
            a = self.rng.uniform(0.3 * weight, 1.2 * weight)
            phi = self.rng.uniform(0.0, 2.0 * math.pi)
            r += a * np.sin(k * theta + phi)

        x = r * np.cos(theta)
        y = r * np.sin(theta)
        self.centerline = np.stack([x, y], axis=1)

    def _generate_f1(self):
        """Generates a closed F1-style circuit: exact straights joined by circular corners.

        A random polygon sets the layout; each vertex becomes a corner whose radius follows its
        turning angle (hairpin, medium, fast sweeper). The polygon is scaled until the lap hits
        `lap_length`, then candidates are rejected until one passes the radius and clearance checks.
        """
        self.is_closed = True
        for _ in range(500):
            poly, radii_scale = self._f1_polygon()
            line = self._f1_fit_length(poly, radii_scale)
            if line is not None and self._f1_valid(line):
                self.centerline = self._f1_start_on_straight(line)
                return
        raise RuntimeError(f"no valid f1 track found for seed {self.cfg.seed}")

    def _f1_polygon(self) -> tuple[np.ndarray, np.ndarray]:
        """Elongated base polygon + inward dents (hairpin pockets) + a chicane on one straight."""
        n = int(self.rng.integers(5, 8))
        step = 2 * math.pi / n
        angles = np.sort(np.arange(n) * step + self.rng.uniform(-0.3, 0.3, n) * step)
        radii = self.rng.uniform(0.75, 1.0, n)
        aspect = self.rng.uniform(1.5, 2.2)
        pts = [np.array([aspect * r * math.cos(t), r * math.sin(t)]) for r, t in zip(radii, angles)]

        edges = self.rng.permutation(n)
        n_dents = int(self.rng.integers(1, 3))
        dents, chicane = set(edges[:n_dents].tolist()), int(edges[n_dents])
        out = []
        for i in range(n):
            p0, p1 = pts[i], pts[(i + 1) % n]
            out.append(p0)
            d = p1 - p0
            normal_in = np.array([-d[1], d[0]]) / np.linalg.norm(d)  # polygon is CCW, so left = inward
            if i in dents:
                out.append(p0 + d * self.rng.uniform(0.4, 0.6) + normal_in * self.rng.uniform(0.25, 0.5))
            elif i == chicane:
                h = self.rng.uniform(0.06, 0.1) * self.rng.choice([-1.0, 1.0])
                out.append(p0 + d * 0.4 + normal_in * h)
                out.append(p0 + d * 0.6 - normal_in * h)
        return np.array(out), self.rng.uniform(0.0, 1.0, len(out))

    def _f1_corner_radius(self, turn: float, u: float) -> float:
        """Corner radius from turning angle: sharp turns are hairpins, gentle ones fast sweepers."""
        r0 = self.cfg.min_radius
        if turn > math.radians(100):
            return r0 * (1.0 + 0.1 * u)
        if turn > math.radians(50):
            return r0 * (1.0 + 0.4 * u)
        return r0 * (1.3 + 0.7 * u)

    def _f1_build(self, poly: np.ndarray, radii_scale: np.ndarray, spacing: float = 0.02) -> np.ndarray | None:
        """Straights + filleted corners through the polygon vertices; None if corners overlap."""
        n = len(poly)
        u_in = poly - np.roll(poly, 1, axis=0)
        edge = np.linalg.norm(u_in, axis=1)  # edge i runs from vertex i-1 to vertex i
        u_in = u_in / edge[:, None]
        u_out = np.roll(u_in, -1, axis=0)
        cross = u_in[:, 0] * u_out[:, 1] - u_in[:, 1] * u_out[:, 0]
        turn = np.arccos(np.clip(np.sum(u_in * u_out, axis=1), -1.0, 1.0))
        radius = np.array([self._f1_corner_radius(turn[i], radii_scale[i]) for i in range(n)])
        tan_len = radius * np.tan(turn / 2)

        # each edge must hold both corners' tangent lengths, plus a short straight
        for _ in range(20):
            need = tan_len + np.roll(tan_len, 1)
            over = need > 0.85 * edge
            if not over.any():
                break
            shrink = np.ones(n)
            fac = 0.85 * edge / need
            shrink[over] = np.minimum(shrink[over], fac[over])
            shrink[np.roll(over, -1)] = np.minimum(shrink[np.roll(over, -1)], np.roll(fac, -1)[np.roll(over, -1)])
            radius = np.maximum(radius * shrink, self.cfg.min_radius)
            tan_len = radius * np.tan(turn / 2)
        else:
            return None
        if (tan_len + np.roll(tan_len, 1) > 0.85 * edge).any():
            return None

        pts = []
        for i in range(n):
            a = poly[i] - tan_len[i] * u_in[i]  # corner entry
            b = poly[i] + tan_len[i] * u_out[i]  # corner exit
            side = 1.0 if cross[i] >= 0 else -1.0
            normal = side * np.array([-u_in[i, 1], u_in[i, 0]])
            centre = a + radius[i] * normal
            start = math.atan2(a[1] - centre[1], a[0] - centre[0])
            k = max(2, int(radius[i] * turn[i] / spacing))
            phi = start + side * np.linspace(0.0, turn[i], k)
            pts.append(centre + radius[i] * np.stack([np.cos(phi), np.sin(phi)], axis=1))
            nxt = poly[(i + 1) % n] - tan_len[(i + 1) % n] * u_out[i]
            k = max(2, int(np.linalg.norm(nxt - b) / spacing))
            pts.append(b + np.linspace(0.0, 1.0, k, endpoint=False)[1:, None] * (nxt - b))
        return np.concatenate(pts)

    @staticmethod
    def _f1_length(line: np.ndarray) -> float:
        return float(np.linalg.norm(np.roll(line, -1, axis=0) - line, axis=1).sum())

    def _f1_fit_length(self, poly: np.ndarray, radii_scale: np.ndarray) -> np.ndarray | None:
        """Scale the polygon (not the corner radii) until the lap is lap_length, then resample evenly."""
        lo, hi = 1.0, 60.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            line = self._f1_build(poly * mid, radii_scale)
            if line is None or self._f1_length(line) < self.cfg.lap_length:
                lo = mid
            else:
                hi = mid
        line = self._f1_build(poly * hi, radii_scale)
        if line is None or abs(self._f1_length(line) - self.cfg.lap_length) > 0.03 * self.cfg.lap_length:
            return None
        line = self._f1_resample(line, 4 * self.cfg.num_samples)
        # light periodic smoothing turns curvature steps into short ramps, so steering does not jump
        sigma = 0.25 / (self._f1_length(line) / len(line))
        offsets = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()
        line = sum(w * np.roll(line, -o, axis=0) for o, w in zip(offsets, kernel))
        return self._f1_resample(line, self.cfg.num_samples)

    def _f1_resample(self, line: np.ndarray, n: int) -> np.ndarray:
        closed = np.vstack([line, line[:1]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
        t = np.linspace(0.0, s[-1], n, endpoint=False)
        return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)

    @staticmethod
    def f1_curvature(line: np.ndarray) -> np.ndarray:
        """Unsigned curvature (1/m) of a closed, evenly sampled line."""
        d1 = (np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)) / 2
        d2 = np.roll(line, -1, axis=0) - 2 * line + np.roll(line, 1, axis=0)
        return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3

    def _f1_valid(self, line: np.ndarray) -> bool:
        """Tightest corner >= 0.9 * min_radius, and separate parts of the track keep `clearance`."""
        if 1.0 / self.f1_curvature(line).max() < 0.9 * self.cfg.min_radius:
            return False
        pts = line[::2]
        ds = self._f1_length(line) / len(pts)
        idx = np.arange(len(pts))
        gap = np.abs(idx[:, None] - idx[None, :])
        path = np.minimum(gap, len(pts) - gap) * ds  # distance along the track
        dist = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
        # nearby points on the same corner are close by geometry; only distant parts must stay apart
        return bool((dist >= np.minimum(self.cfg.clearance, 0.9 * path) - 1e-6).all())

    def _f1_start_on_straight(self, line: np.ndarray) -> np.ndarray:
        """Rotate the samples so index 0 (the spawn / start line) sits mid-way along the longest straight."""
        straight = self.f1_curvature(line) < 0.05
        if straight.all() or not straight.any():
            return line
        first_curve = int(np.argmin(straight))
        rolled = np.roll(straight, -first_curve)
        best, best_len, run_start, run = 0, 0, 0, 0
        for i, flag in enumerate(rolled):
            if flag:
                run_start = i if run == 0 else run_start
                run += 1
                if run > best_len:
                    best, best_len = run_start, run
            else:
                run = 0
        return np.roll(line, -((first_curve + best + best_len // 2) % len(line)), axis=0)

    def _generate_random_spline(self):
        """Generates an organic random spline with randomized waypoint offsets."""
        self.is_closed = False
        num_wp = self.rng.integers(7, 12)
        s_wp = np.linspace(0, self.cfg.length, num_wp)

        y_wp = np.zeros(num_wp)
        for i in range(2, num_wp):
            max_dev = min(4.0, 0.4 * s_wp[i])
            y_wp[i] = y_wp[i - 1] + self.rng.uniform(-1.8, 1.8)
            y_wp[i] = np.clip(y_wp[i], -max_dev, max_dev)

        from scipy.interpolate import CubicSpline

        cs = CubicSpline(s_wp, y_wp)
        s_fine = np.linspace(0, self.cfg.length, self.cfg.num_samples)
        y_fine = cs(s_fine)

        self.centerline = np.stack([s_fine, y_fine], axis=1)

    def _compute_geometry(self):
        """Calculates tangent vectors, unit normals, and left/right boundary lines."""
        if self.is_closed:
            # Finite differences with periodic circular wrap
            diff = np.roll(self.centerline, -1, axis=0) - np.roll(self.centerline, 1, axis=0)
        else:
            diff = np.diff(self.centerline, axis=0, append=[self.centerline[-1]])

        lengths = np.linalg.norm(diff, axis=1, keepdims=True)
        lengths[lengths < 1e-6] = 1e-6
        self.tangents = diff / lengths

        # Unit normal pointing left: (-ty, tx)
        self.normals = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1)

        half_w = self.cfg.track_width / 2.0
        self.left_line = self.centerline + half_w * self.normals
        self.right_line = self.centerline - half_w * self.normals

    def get_start_pose(self) -> tuple[np.ndarray, float]:
        """Returns the recommended spawn position (x, y, z) and yaw (rad) for the robot."""
        x0, y0 = self.centerline[0]
        tx, ty = self.tangents[0]
        yaw0 = math.atan2(ty, tx)
        return np.array([x0, y0, 0.03], dtype=np.float32), yaw0

    def build_usd_meshes(self, stage: Usd.Stage, root_path: str = "/World/Track"):
        """Creates 3D ribbon meshes for the left and right boundary lines in the USD stage."""
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        track_prim = stage.DefinePrim(root_path, "Xform")
        stage.SetDefaultPrim(track_prim)

        line_mat_path = f"{root_path}/LineMaterial"
        line_mat = self._create_pbr_material(
            stage, line_mat_path, color=self.cfg.line_color, emissive=self.cfg.line_emissive, roughness=0.3
        )

        self._create_ribbon_mesh(
            stage, f"{root_path}/LeftBoundaryLine", line_center=self.left_line, normals=self.normals, material=line_mat
        )

        self._create_ribbon_mesh(
            stage,
            f"{root_path}/RightBoundaryLine",
            line_center=self.right_line,
            normals=self.normals,
            material=line_mat,
        )

    def get_track_bounds(self) -> tuple[float, float, float, float]:
        """Returns (x_min, x_max, y_min, y_max) covering both boundary lines."""
        all_pts = np.vstack([self.left_line, self.right_line])
        return (
            float(np.min(all_pts[:, 0])),
            float(np.max(all_pts[:, 0])),
            float(np.min(all_pts[:, 1])),
            float(np.max(all_pts[:, 1])),
        )

    def build_top_down_camera(
        self,
        stage: Usd.Stage,
        camera_path: str = "/World/TopDownCamera",
        margin_factor: float = 1.25,
        focal_length: float = 24.0,
        aperture: float = 20.955,
    ) -> tuple[str, float]:
        """Creates a top-down camera positioned above the track center framing the whole path."""
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        x_min, x_max, y_min, y_max = self.get_track_bounds()
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        span = max(x_max - x_min, y_max - y_min) * margin_factor
        height = max((span / 2.0) * (2.0 * focal_length / aperture), 10.0)

        cam_prim = stage.DefinePrim(camera_path, "Camera")
        cam_geom = UsdGeom.Camera(cam_prim)
        cam_geom.CreateFocalLengthAttr(focal_length)
        cam_geom.CreateHorizontalApertureAttr(aperture)
        cam_geom.CreateVerticalApertureAttr(aperture)
        cam_geom.CreateClippingRangeAttr(Gf.Vec2f(0.1, 10000.0))

        xform = UsdGeom.Xformable(cam_prim)
        xform.AddTranslateOp().Set(Gf.Vec3f(cx, cy, height))
        xform.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        return camera_path, height

    def _create_ribbon_mesh(
        self,
        stage: Usd.Stage,
        mesh_path: str,
        line_center: np.ndarray,
        normals: np.ndarray,
        material: UsdShade.Material,
    ):
        """Constructs a UsdGeom.Mesh ribbon along the given path points."""
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        half_thick = self.cfg.line_thickness / 2.0
        z_height = 0.005  # Elevated above ground to ensure vivid visibility and prevent z-fighting

        n_pts = len(line_center)
        v_left = line_center + half_thick * normals
        v_right = line_center - half_thick * normals

        points = []
        for i in range(n_pts):
            points.append(Gf.Vec3f(float(v_left[i, 0]), float(v_left[i, 1]), z_height))
            points.append(Gf.Vec3f(float(v_right[i, 0]), float(v_right[i, 1]), z_height))

        num_segments = n_pts if self.is_closed else (n_pts - 1)
        face_vertex_counts = [4] * num_segments
        face_vertex_indices = []

        for i in range(num_segments):
            idx0 = 2 * i
            idx1 = 2 * i + 1
            next_i = (i + 1) % n_pts if self.is_closed else (i + 1)
            idx2 = 2 * next_i + 1
            idx3 = 2 * next_i
            face_vertex_indices.extend([idx0, idx1, idx2, idx3])

        mesh.CreatePointsAttr(points)
        mesh.CreateExtentAttr(UsdGeom.PointBased(mesh).ComputeExtent(points))
        mesh.CreateFaceVertexCountsAttr(face_vertex_counts)
        mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
        mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * len(points))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*self.cfg.line_color)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def build_ground_plane(self, stage: Usd.Stage, ground_path: str = "/World/Ground"):
        """Constructs the dark asphalt ground plane with randomized PBR properties."""
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        mat_path = "/World/Looks/GroundMaterial"
        ground_mat = self._create_pbr_material(
            stage, mat_path, color=self.cfg.ground_color, emissive=(0.0, 0.0, 0.0), roughness=self.cfg.ground_roughness
        )

        ground_geom = UsdGeom.Plane.Define(stage, ground_path)
        ground_geom.CreateAxisAttr("Z")
        ground_geom.CreateWidthAttr(self.cfg.ground_size)
        ground_geom.CreateLengthAttr(self.cfg.ground_size)
        ground_geom.CreateDisplayColorAttr([Gf.Vec3f(*self.cfg.ground_color)])
        UsdShade.MaterialBindingAPI.Apply(ground_geom.GetPrim()).Bind(ground_mat)

    def build_lighting(self, stage: Usd.Stage):
        """Constructs balanced lighting (DomeLight + Distant SunLight)."""
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(self.cfg.dome_intensity)
        dome_light.CreateColorAttr(Gf.Vec3f(0.8, 0.85, 0.95))

        sun_light = UsdLux.DistantLight.Define(stage, "/World/SunLight")
        sun_light.CreateIntensityAttr(self.cfg.sun_intensity)
        sun_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.92))
        sun_light.AddRotateXYZOp().Set(Gf.Vec3f(-self.cfg.sun_elevation_deg, self.cfg.sun_azimuth_deg, 0.0))

    def _create_pbr_material(self, stage: Usd.Stage, path: str, color, emissive, roughness):
        Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _get_pxr()
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat
