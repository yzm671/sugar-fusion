from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.sim.spawners.from_files import UsdFileCfg
import isaaclab.sim as sim_utils


BIGBOX_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/big_box/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.75),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)


CHAIR_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/chair/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=3.0),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)

BOTTLE_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/bottle/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            angular_damping=0.2
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.75),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)

SMALLBOX_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/small_box/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)


def apply_dataset_box_spec(env_cfg, *motion_folders: str | None) -> bool:
    """Override `env_cfg.scene.obj` with the dataset's aligned convex-hull USD asset when
    `box_spec.json` is present (e.g. `data/OmniCarryBox` from `OmniRetarget_Dataset`).

    Fail-fast: refuses silent fallback to `CuboidCfg` if `box_spec.json` is detected without
    a companion `.usda`/`.usd` asset, because a cuboid approximation causes >42% hand/body penetration.
    Preserves 100% original `SMALLBOX_CFG` USD behavior when running standard SUGAR datasets.
    """
    import json
    from pathlib import Path

    for folder in motion_folders:
        if not folder:
            continue
        p = Path(folder)
        for cand in (p / "box_spec.json", p.parent / "box_spec.json"):
            if not cand.is_file():
                continue
            meta = json.loads(cand.read_text(encoding="utf-8"))
            mass = float(meta.get("mass_kg", 0.5))
            usd_rel = str(meta.get("usd_file", "obj_aligned.usda"))
            usd_candidates = [
                cand.parent / usd_rel,
                cand.parent / "obj_aligned.usda",
                cand.parent / "obj_aligned.usd",
            ]
            usd_path = next((u for u in usd_candidates if u.is_file()), None)
            if usd_path is None:
                raise FileNotFoundError(
                    f"[Dataset Box Override] Found `{cand}`, but no convex-hull USD asset exists "
                    f"(checked {[str(x) for x in usd_candidates]}). "
                    f"CuboidCfg fallback is disabled to prevent severe penetration; please re-run "
                    f"`scripts/sugar_rl/convert_omniretarget_to_sugar.py`."
                )

            prim_path = getattr(env_cfg.scene.obj, "prim_path", "{ENV_REGEX_NS}/Obj")
            env_cfg.scene.obj = RigidObjectCfg(
                prim_path=prim_path,
                spawn=UsdFileCfg(
                    usd_path=str(usd_path.resolve()),
                    scale=(1.0, 1.0, 1.0),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=False,
                        max_depenetration_velocity=1.0,
                    ),
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
            )

            # Apply calibrated DR ranges from `box_spec.json` so training doesn't inherit extreme
            # `restitution=(0.0, 0.5)`, `friction=(0.2, 0.8)`, or `mass=(0.5, 2.0)` defaults!
            dr_notes: list[str] = []
            ev = getattr(env_cfg, "events", None)
            if ev is not None:
                obj_mat = getattr(ev, "obj_physics_material", None)
                if obj_mat is not None and isinstance(getattr(obj_mat, "params", None), dict):
                    p_obj = obj_mat.params
                    if "obj_static_friction_range" in meta:
                        r = tuple(float(x) for x in meta["obj_static_friction_range"])
                        p_obj["static_friction_range"] = r
                        dr_notes.append(f"obj_sf={r}")
                    if "obj_dynamic_friction_range" in meta:
                        r = tuple(float(x) for x in meta["obj_dynamic_friction_range"])
                        p_obj["dynamic_friction_range"] = r
                        dr_notes.append(f"obj_df={r}")
                    if "obj_restitution_range" in meta:
                        r_raw = tuple(float(x) for x in meta["obj_restitution_range"])
                        # Cardboard box restitution capped <= 0.05 (kills bouncy-ball grasp recoil!)
                        r = (max(0.0, r_raw[0]), min(0.05, r_raw[1]))
                        p_obj["restitution_range"] = r
                        dr_notes.append(f"obj_restit={r}")
                rob_mat = getattr(ev, "robot_physics_material", None)
                if rob_mat is not None and isinstance(getattr(rob_mat, "params", None), dict):
                    p_rob = rob_mat.params
                    # Rubber hands & feet are damped (not 0.5 bouncy springs) and not 0.3 ice-skating!
                    p_rob["static_friction_range"] = (0.6, 1.4)
                    p_rob["dynamic_friction_range"] = (0.5, 1.2)
                    p_rob["restitution_range"] = (0.0, 0.05)
                    dr_notes.append("rob_fric=(0.6-1.4/0.5-1.2),rob_restit=(0.0,0.05)")
                obj_mass_ev = getattr(ev, "obj_mass", None)
                if (
                    obj_mass_ev is not None
                    and isinstance(getattr(obj_mass_ev, "params", None), dict)
                    and "obj_mass_scale_range" in meta
                ):
                    r = tuple(float(x) for x in meta["obj_mass_scale_range"])
                    obj_mass_ev.params["mass_distribution_params"] = r
                    dr_notes.append(f"obj_mass_scale={r}")

            dr_str = f", DR=[{', '.join(dr_notes)}]" if dr_notes else ""
            print(
                f"[Dataset Box Override] Loaded `{cand}` ({meta.get('dataset', 'custom')}): "
                f"UsdFileCfg convexHull usd_path=`{usd_path.resolve()}`, mass={mass} kg, "
                f"max_depenetration_velocity=1.0{dr_str}"
            )
            return True
    return False
