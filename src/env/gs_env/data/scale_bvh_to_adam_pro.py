import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from bvh_parser import BVHParser


def _parse_vec3(text: Optional[str], default: np.ndarray) -> np.ndarray:
    if text is None:
        return default.copy()
    vals = [float(x) for x in text.strip().split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 values, got: {text}")
    return np.asarray(vals, dtype=np.float64)


def _parse_quat_wxyz(text: Optional[str]) -> R:
    if text is None:
        return R.identity()
    vals = [float(x) for x in text.strip().split()]
    if len(vals) != 4:
        raise ValueError(f"Expected 4 values, got: {text}")
    # SciPy<1.10 does not support scalar_first; convert wxyz -> xyzw manually.
    wxyz = np.asarray(vals, dtype=np.float64)
    xyzw = np.asarray([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64)
    return R.from_quat(xyzw)


def _collect_xml_body_world_poses(xml_path: Path) -> dict[str, tuple[np.ndarray, R]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("No <worldbody> found in xml")

    poses: dict[str, tuple[np.ndarray, R]] = {}

    def walk(body_elem: ET.Element, p_parent: np.ndarray, r_parent: R) -> None:
        name = body_elem.attrib.get("name")
        pos_local = _parse_vec3(body_elem.attrib.get("pos"), np.zeros(3))
        rot_local = _parse_quat_wxyz(body_elem.attrib.get("quat"))

        p_world = p_parent + r_parent.apply(pos_local)
        r_world = r_parent * rot_local
        if name:
            poses[name] = (p_world, r_world)

        for child in body_elem.findall("body"):
            walk(child, p_world, r_world)

    for top_body in worldbody.findall("body"):
        walk(top_body, np.zeros(3), R.identity())

    return poses


def _safe_unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.zeros_like(v)
    return v / n


def _safe_align(src_vec: np.ndarray, tgt_vec: np.ndarray) -> R:
    src_u = _safe_unit(src_vec)
    tgt_u = _safe_unit(tgt_vec)
    if np.linalg.norm(src_u) < 1e-8 or np.linalg.norm(tgt_u) < 1e-8:
        return R.identity()
    rot, _ = R.align_vectors(tgt_u[None, :], src_u[None, :])
    return rot


def _safe_rescale(vec: np.ndarray, target_len: float) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n < 1e-8:
        return vec.copy()
    return vec * (target_len / n)


def _read_config_pairs(config_path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in config_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" not in s:
            continue
        src, tgt = s.split(":", 1)
        pairs.append((src.strip(), tgt.strip()))
    return pairs


def _joint_target_to_xml_body(target_name: str) -> str:
    mapping = {
        "pelvis": "pelvis",
        "torso": "torso",
        "ankle_Left": "toeLeft",
        "ankle_Right": "toeRight",
        "shoulderPitch_Left": "shoulderPitchLeft",
        "shoulderPitch_Right": "shoulderPitchRight",
        "shoulderRoll_Left": "shoulderRollLeft",
        "shoulderRoll_Right": "shoulderRollRight",
        "shoulderYaw_Left": "shoulderYawLeft",
        "shoulderYaw_Right": "shoulderYawRight",
        "elbow_Left": "elbowLeft",
        "elbow_Right": "elbowRight",
        "wristYaw_Left": "wristYawLeft",
        "wristYaw_Right": "wristYawRight",
        "wristPitch_Left": "wristPitchLeft",
        "wristPitch_Right": "wristPitchRight",
        "wristRoll_Left": "wristRollLeft",
        "wristRoll_Right": "wristRollRight",
    }
    if target_name not in mapping:
        raise ValueError(f"Unsupported target joint name in config: {target_name}")
    return mapping[target_name]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scale-compensate BVH skeleton using Adam Pro body proportions (no retarget)."
    )
    parser.add_argument(
        "--bvh",
        type=Path,
        default=Path("src/env/gs_env/data/run.bvh"),
        help="Input BVH file",
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=Path("assets/robot/adam_pro/adam_pro.xml"),
        help="Adam Pro xml file",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/env/gs_env/data/config.yaml"),
        help="Keypoint mapping config",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/env/gs_env/data/run_scaled_to_adam_pro.npz"),
        help="Output npz path",
    )
    args = parser.parse_args()

    if not args.bvh.exists():
        raise FileNotFoundError(f"BVH not found: {args.bvh}")
    if not args.xml.exists():
        raise FileNotFoundError(f"XML not found: {args.xml}")
    if not args.config.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    # 1) Parse BVH
    bvh = BVHParser(bvh_file_path=str(args.bvh))
    bvh.parse()
    bvh_joint_names = bvh.get_joints_names()
    bvh_name_to_idx = {n: i for i, n in enumerate(bvh_joint_names)}
    all_pos, all_rot_mats = bvh.all_frame_poses()  # (T, J, 3), (T, J, 3, 3)

    # 2) Parse config mapping (keep exact order, including duplicated Spine1)
    key_pairs = _read_config_pairs(args.config)
    if len(key_pairs) == 0:
        raise ValueError(f"No keypoint mapping found in config: {args.config}")
    target_by_src = {src: tgt for src, tgt in key_pairs}

    required_src = {
        "Hips",
        "Spine1",
        "LeftArm",
        "RightArm",
        "LeftForeArm",
        "RightForeArm",
        "LeftHand",
        "RightHand",
        "LeftFoot",
        "RightFoot",
    }
    missing = [k for k in required_src if k not in bvh_name_to_idx]
    if missing:
        raise ValueError(f"Missing required BVH joints: {missing}")

    # 3) Parse Adam Pro xml and compute target geometric references
    xml_poses = _collect_xml_body_world_poses(args.xml)
    l_arm_body = _joint_target_to_xml_body(target_by_src.get("LeftArm", "shoulderPitch_Left"))
    r_arm_body = _joint_target_to_xml_body(target_by_src.get("RightArm", "shoulderPitch_Right"))
    l_fore_body = _joint_target_to_xml_body(target_by_src.get("LeftForeArm", "elbow_Left"))
    r_fore_body = _joint_target_to_xml_body(target_by_src.get("RightForeArm", "elbow_Right"))
    l_hand_body = _joint_target_to_xml_body(target_by_src.get("LeftHand", "wristRoll_Left"))
    r_hand_body = _joint_target_to_xml_body(target_by_src.get("RightHand", "wristRoll_Right"))

    needed_xml_names = [
        "pelvis",
        "torso",
        l_arm_body,
        r_arm_body,
        l_fore_body,
        r_fore_body,
        l_hand_body,
        r_hand_body,
    ]
    for n in needed_xml_names:
        if n not in xml_poses:
            raise ValueError(f"XML body '{n}' not found in {args.xml}")

    p_pelvis = xml_poses["pelvis"][0]
    p_torso = xml_poses["torso"][0]
    p_l_shoulder = xml_poses[l_arm_body][0]
    p_r_shoulder = xml_poses[r_arm_body][0]
    p_l_elbow = xml_poses[l_fore_body][0]
    p_r_elbow = xml_poses[r_fore_body][0]
    p_l_wrist = xml_poses[l_hand_body][0]
    p_r_wrist = xml_poses[r_hand_body][0]

    target_len_spine = np.linalg.norm(p_torso - p_pelvis)
    target_len_l_shoulder = np.linalg.norm(p_l_shoulder - p_torso)
    target_len_r_shoulder = np.linalg.norm(p_r_shoulder - p_torso)
    target_len_l_upper = np.linalg.norm(p_l_elbow - p_l_shoulder)
    target_len_r_upper = np.linalg.norm(p_r_elbow - p_r_shoulder)
    target_len_l_fore = np.linalg.norm(p_l_wrist - p_l_elbow)
    target_len_r_fore = np.linalg.norm(p_r_wrist - p_r_elbow)

    # 4) Build static pose-difference correction rotations from rest pose
    i_hips = bvh_name_to_idx["Hips"]
    i_spine = bvh_name_to_idx["Spine1"]
    i_l_arm = bvh_name_to_idx["LeftArm"]
    i_r_arm = bvh_name_to_idx["RightArm"]
    i_l_fore = bvh_name_to_idx["LeftForeArm"]
    i_r_fore = bvh_name_to_idx["RightForeArm"]
    i_l_hand = bvh_name_to_idx["LeftHand"]
    i_r_hand = bvh_name_to_idx["RightHand"]
    i_l_foot = bvh_name_to_idx["LeftFoot"]
    i_r_foot = bvh_name_to_idx["RightFoot"]

    rest = all_pos[0]
    src_v_l_shoulder = rest[i_l_arm] - rest[i_spine]
    src_v_r_shoulder = rest[i_r_arm] - rest[i_spine]
    src_v_l_upper = rest[i_l_fore] - rest[i_l_arm]
    src_v_r_upper = rest[i_r_fore] - rest[i_r_arm]
    src_v_l_fore = rest[i_l_hand] - rest[i_l_fore]
    src_v_r_fore = rest[i_r_hand] - rest[i_r_fore]

    tgt_v_l_shoulder = p_l_shoulder - p_torso
    tgt_v_r_shoulder = p_r_shoulder - p_torso
    tgt_v_l_upper = p_l_elbow - p_l_shoulder
    tgt_v_r_upper = p_r_elbow - p_r_shoulder
    tgt_v_l_fore = p_l_wrist - p_l_elbow
    tgt_v_r_fore = p_r_wrist - p_r_elbow

    rot_corr_l_shoulder = _safe_align(src_v_l_shoulder, tgt_v_l_shoulder)
    rot_corr_r_shoulder = _safe_align(src_v_r_shoulder, tgt_v_r_shoulder)
    rot_corr_l_upper = _safe_align(src_v_l_upper, tgt_v_l_upper)
    rot_corr_r_upper = _safe_align(src_v_r_upper, tgt_v_r_upper)
    rot_corr_l_fore = _safe_align(src_v_l_fore, tgt_v_l_fore)
    rot_corr_r_fore = _safe_align(src_v_r_fore, tgt_v_r_fore)

    # 5) Per-frame body compensation (no robot IK retarget)
    # Keep lower body anchors (root + feet) exactly as BVH.

    nframes = all_pos.shape[0]
    output_positions = np.zeros((nframes, len(key_pairs), 3), dtype=np.float64)
    output_rot_quat_wxyz = np.zeros((nframes, len(key_pairs), 4), dtype=np.float64)
    output_transforms = np.zeros((nframes, len(key_pairs), 4, 4), dtype=np.float64)

    # Also keep a "list of list" object layout as requested
    frame_list_payload: list[list[dict[str, object]]] = []

    for f in range(nframes):
        pos = all_pos[f]
        rot = all_rot_mats[f]

        # Base anchors
        hips_new = pos[i_hips].copy()
        spine_new = hips_new + _safe_rescale(pos[i_spine] - pos[i_hips], target_len_spine)

        # Lower body: keep root/feet exactly as BVH.
        l_foot_new = pos[i_l_foot].copy()
        r_foot_new = pos[i_r_foot].copy()

        # Shoulder anchors are rigid on robot torso (no torso->shoulder joint).
        # So LeftArm/RightArm positions are fixed offsets from Spine1 each frame.
        l_arm_new = spine_new + _safe_rescale(tgt_v_l_shoulder, target_len_l_shoulder)
        r_arm_new = spine_new + _safe_rescale(tgt_v_r_shoulder, target_len_r_shoulder)

        # Upper arms
        l_upper_dir = rot_corr_l_upper.apply(pos[i_l_fore] - pos[i_l_arm])
        r_upper_dir = rot_corr_r_upper.apply(pos[i_r_fore] - pos[i_r_arm])
        l_fore_new = l_arm_new + _safe_rescale(l_upper_dir, target_len_l_upper)
        r_fore_new = r_arm_new + _safe_rescale(r_upper_dir, target_len_r_upper)

        # Forearms
        l_forearm_dir = rot_corr_l_fore.apply(pos[i_l_hand] - pos[i_l_fore])
        r_forearm_dir = rot_corr_r_fore.apply(pos[i_r_hand] - pos[i_r_fore])
        l_hand_new = l_fore_new + _safe_rescale(l_forearm_dir, target_len_l_fore)
        r_hand_new = r_fore_new + _safe_rescale(r_forearm_dir, target_len_r_fore)

        pos_map = {
            "Hips": hips_new,
            "Spine1": spine_new,
            "LeftFoot": l_foot_new,
            "RightFoot": r_foot_new,
            "LeftArm": l_arm_new,
            "RightArm": r_arm_new,
            "LeftForeArm": l_fore_new,
            "RightForeArm": r_fore_new,
            "LeftHand": l_hand_new,
            "RightHand": r_hand_new,
        }

        # Rotations: keep BVH world frame; arm chain additionally gets static pose correction
        rot_map = {
            "Hips": R.from_matrix(rot[i_hips]),
            "Spine1": R.from_matrix(rot[i_spine]),
            "LeftFoot": R.from_matrix(rot[i_l_foot]),
            "RightFoot": R.from_matrix(rot[i_r_foot]),
            "LeftArm": rot_corr_l_shoulder * R.from_matrix(rot[i_l_arm]),
            "RightArm": rot_corr_r_shoulder * R.from_matrix(rot[i_r_arm]),
            "LeftForeArm": rot_corr_l_upper * R.from_matrix(rot[i_l_fore]),
            "RightForeArm": rot_corr_r_upper * R.from_matrix(rot[i_r_fore]),
            "LeftHand": rot_corr_l_fore * R.from_matrix(rot[i_l_hand]),
            "RightHand": rot_corr_r_fore * R.from_matrix(rot[i_r_hand]),
        }

        one_frame_list: list[dict[str, object]] = []
        for k, (src_name, tgt_name) in enumerate(key_pairs):
            if src_name not in pos_map:
                raise ValueError(
                    f"Config source joint '{src_name}' not supported by this script. "
                    "Supported: Hips/Spine1/LeftFoot/RightFoot/LeftArm/RightArm/"
                    "LeftForeArm/RightForeArm/LeftHand/RightHand"
                )
            p = pos_map[src_name].astype(np.float64)
            # SciPy old versions return xyzw; convert to wxyz for output consistency.
            xyzw = rot_map[src_name].as_quat().astype(np.float64)
            q = np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)  # wxyz

            # Build 4x4 transform
            t = np.eye(4, dtype=np.float64)
            t[:3, :3] = rot_map[src_name].as_matrix()
            t[:3, 3] = p

            output_positions[f, k] = p
            output_rot_quat_wxyz[f, k] = q
            output_transforms[f, k] = t
            one_frame_list.append(
                {
                    "source_name": src_name,
                    "target_name": tgt_name,
                    "pos": p,
                    "rot_quat_wxyz": q,
                    "transform": t,
                }
            )
        frame_list_payload.append(one_frame_list)

    out_parent = args.output.parent
    out_parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        fps=np.asarray(1.0 / bvh.frame_time, dtype=np.float64),
        source_bvh=str(args.bvh),
        source_xml=str(args.xml),
        global_scale_ratio=np.asarray(1.0, dtype=np.float64),
        key_sources=np.asarray([p[0] for p in key_pairs], dtype=object),
        key_targets=np.asarray([p[1] for p in key_pairs], dtype=object),
        positions=output_positions,              # (T, K, 3)
        rotations_quat_wxyz=output_rot_quat_wxyz,  # (T, K, 4)
        transforms=output_transforms,            # (T, K, 4, 4)
        frame_data=np.asarray(frame_list_payload, dtype=object),  # list-like per-frame payload
    )

    print(f"Saved: {args.output}")
    print(f"Frames: {nframes}, Keypoints per frame: {len(key_pairs)}, FPS: {1.0 / bvh.frame_time:.4f}")


if __name__ == "__main__":
    main()
