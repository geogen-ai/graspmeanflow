"""Isaac Gym grasp-success evaluation (headless, GPU PhysX).

Protocol ported from grasp_diffusion / SE(3)-DiffusionFields isaac_evaluation
(https://github.com/robotgradient/grasp_diffusion, MIT License,
Copyright (c) 2022 Julen Urain; the MIT permission notice of that project
applies to the ported protocol logic)
(the harness EquiGraspFlow's success-rate numbers descend from) and aligned to
EGF paper App. B.3 ("gripper and object float without obstacles; after grasping,
the gripper is shaken to assess success"):

  * Object + floating Panda hand both have gravity DISABLED (they float).
  * Gripper = grasp_diffusion's exact asset: hand.obj + solid full_filled_finger.obj,
    with the panda_hand -> vis +90 deg z convention. Grasp pose H is applied to the
    hand root link (ACRONYM convention; pads span ~z in [0.058,0.112] ahead of root).
  * Fingers close by torque (constant squeeze effort), matching their torque grip.
  * Perturb: 6-direction velocity impulses on the object (shake, by relativity since
    the hand is fixed-base). success = object stays within THRESH of its held pose.

Env knobs: GRASPS, OUTDIR, OUT, Z_OFF, SQUEEZE, CLOSE_STEPS, VSHAKE, THRESH,
           SUBSTEPS, POS_ITERS, FRICTION, VHACD_RES, DEBUG_GRIP.
Run inside the isaacgym py38 env on a GPU node.
"""
import os, json
import numpy as np
from isaacgym import gymapi

GRASPS = os.environ["GRASPS"]
OUTDIR = os.environ["OUTDIR"]
OUT = os.environ["OUT"]
THRESH = float(os.environ.get("THRESH", "0.10"))
Z_OFF = float(os.environ.get("Z_OFF", "0"))          # frame offset along gripper approach (+z of hand root)
SQUEEZE = float(os.environ.get("SQUEEZE", "40"))      # constant closing effort per finger (N)
CLOSE_STEPS = int(os.environ.get("CLOSE_STEPS", "120"))
VSHAKE = float(os.environ.get("VSHAKE", "0.5"))
SHAKE_STEPS = int(os.environ.get("SHAKE_STEPS", "80"))   # long enough that a FREE object drifts >> THRESH
FRICTION = float(os.environ.get("FRICTION", "3"))
SUBSTEPS = int(os.environ.get("SUBSTEPS", "2"))
POS_ITERS = int(os.environ.get("POS_ITERS", "25"))
VHACD_RES = int(os.environ.get("VHACD_RES", "200000"))
MODE = os.environ.get("MODE", "shake")               # "shake" (velocity impulses) | "lift" (gravity-hold)
LIFT_G = float(os.environ.get("LIFT_G", "9.81"))     # gravity magnitude for the lift/hold test
LIFT_STEPS = int(os.environ.get("LIFT_STEPS", "150"))

d = np.load(GRASPS, allow_pickle=True)
G = d["grasps"].astype(np.float64)          # (I, NG, 4, 4) metric, object frame == world
if Z_OFF != 0.0:
    off = np.eye(4); off[2, 3] = Z_OFF
    G = G @ off                             # local +z (approach) shift of the hand
meshes = json.loads(str(d["meshes"]))
I, NG = G.shape[0], G.shape[1]
print(f"grasps={GRASPS} instances={I} per={NG} squeeze={SQUEEZE} zoff={Z_OFF}", flush=True)

gym = gymapi.acquire_gym()
IG_ASSETS = os.environ["IG_ASSETS"]


def make_sim():
    p = gymapi.SimParams()
    p.dt = 1.0 / 250.0
    p.substeps = SUBSTEPS
    p.up_axis = gymapi.UP_AXIS_Z
    # shake mode: gravity-free (both actors float). lift mode: real gravity acts on the
    # object (SE3-DiF-style) so the grasp must hold the object's weight after release.
    p.gravity = gymapi.Vec3(0, 0, -LIFT_G) if MODE == "lift" else gymapi.Vec3(0, 0, 0)
    p.physx.solver_type = 1
    p.physx.num_position_iterations = POS_ITERS
    p.physx.num_velocity_iterations = 1
    p.physx.contact_offset = 0.001
    p.physx.rest_offset = 0.0
    p.physx.friction_offset_threshold = 0.001
    p.physx.friction_correlation_distance = 0.0005
    p.physx.use_gpu = True
    p.use_gpu_pipeline = False
    return gym.create_sim(0, -1, gymapi.SIM_PHYSX, p), p


def obj_urdf(mesh_file):
    stem = mesh_file.replace(".obj", "")
    path = f"{OUTDIR}/urdf_{stem}.urdf"
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(f"""<?xml version="1.0"?>
<robot name="obj"><link name="base">
  <visual><geometry><mesh filename="{mesh_file}"/></geometry></visual>
  <collision><geometry><mesh filename="{mesh_file}"/></geometry></collision>
  <inertial><mass value="0.15"/>
    <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
</link></robot>""")
    return os.path.basename(path)


def mat2quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s, 0.25*s])
    i = np.argmax([R[0,0], R[1,1], R[2,2]])
    j, k = (i+1) % 3, (i+2) % 3
    s = np.sqrt(R[i,i]-R[j,j]-R[k,k]+1.0) * 2
    q = np.zeros(4)
    q[i] = 0.25*s; q[j] = (R[j,i]+R[i,j])/s; q[k] = (R[k,i]+R[i,k])/s; q[3] = (R[k,j]-R[j,k])/s
    return q


def T_to_pose(T):
    q = mat2quat(T[:3, :3])
    return gymapi.Transform(gymapi.Vec3(*T[:3, 3]), gymapi.Quat(q[0], q[1], q[2], q[3]))


def mesh_ok(path):
    """Reject degenerate meshes (too few verts/faces or near-zero extent) that crash
    PhysX vhacd convex cooking. Pure-python OBJ parse (no deps)."""
    try:
        nv = nf = 0; mn = [1e9]*3; mx = [-1e9]*3
        for l in open(path):
            if l.startswith("v "):
                p = l.split(); nv += 1
                for j in range(3):
                    x = float(p[1+j]); mn[j] = min(mn[j], x); mx[j] = max(mx[j], x)
            elif l.startswith("f "):
                nf += 1
        ext = min(mx[j]-mn[j] for j in range(3)) if nv else 0.0
        return nv >= 8 and nf >= 8 and ext > 1e-4
    except Exception:
        return False


MASK_OUT = os.environ.get("MASK_OUT", "")     # npz of per-instance success masks (ReQFlow)
# Meshes that pass mesh_ok but abort PhysX convex cooking (e.g. Book_16): skip them
# identically for every method and EXCLUDE from the denominator (n=0), unlike the
# degenerate path below — an unsimulable mesh is the simulator's failure, not the method's.
SKIP_MESH = [s for s in os.environ.get("SKIP_MESH", "").split(",") if s]
masks = {}
results = {}
succ_total, n_total = 0, 0
for i in range(I):
    if any(s in meshes[i] for s in SKIP_MESH):
        print(f"[{i+1}/{I}] {meshes[i]}: SKIP (blacklist, excluded from denominator)", flush=True)
        if MASK_OUT: masks[f"m{i}"] = np.zeros(NG, dtype=bool)
        results[meshes[i]] = {"succ": 0, "n": 0, "skipped": True}
        continue
    if not mesh_ok(os.path.join(OUTDIR, meshes[i])):
        print(f"[{i+1}/{I}] {meshes[i]}: SKIP (degenerate mesh)", flush=True)
        if MASK_OUT: masks[f"m{i}"] = np.zeros(NG, dtype=bool)
        results[meshes[i]] = {"succ": 0, "n": NG}; n_total += NG
        continue
    sim, params = make_sim()
    # object asset (float, vhacd concave collision)
    ao = gymapi.AssetOptions()
    ao.fix_base_link = False
    ao.disable_gravity = (MODE != "lift")     # lift mode lets gravity load the grasp
    ao.density = 1000.0
    ao.vhacd_enabled = True
    ao.vhacd_params = gymapi.VhacdParams()
    ao.vhacd_params.resolution = VHACD_RES
    ao.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
    obj_asset = gym.load_asset(sim, OUTDIR, obj_urdf(meshes[i]), ao)
    # gripper asset (grasp_diffusion hand + solid fingers), fixed base, floats
    go = gymapi.AssetOptions()
    go.fix_base_link = True
    go.disable_gravity = True
    go.vhacd_enabled = True
    grip_asset = gym.load_asset(sim, IG_ASSETS, "urdf/gd_hand/panda_gd_floating.urdf", go)

    envs, objs, grips = [], [], []
    n = NG
    spacing = 1.5
    per_row = int(np.ceil(np.sqrt(n)))
    for g in range(n):
        env = gym.create_env(sim, gymapi.Vec3(-spacing, -spacing, -spacing),
                             gymapi.Vec3(spacing, spacing, spacing), per_row)
        obj = gym.create_actor(env, obj_asset, gymapi.Transform(), f"obj{g}", g, 0)
        grip = gym.create_actor(env, grip_asset, T_to_pose(G[i, g]), f"grip{g}", g, 0)
        if FRICTION > 0:
            for actor in (obj, grip):
                sp = gym.get_actor_rigid_shape_properties(env, actor)
                for s in sp: s.friction = FRICTION; s.rolling_friction = 0.01
                gym.set_actor_rigid_shape_properties(env, actor, sp)
        # finger DOFs -> torque (effort) mode, no stiffness
        dp = gym.get_actor_dof_properties(env, grip)
        dp["driveMode"][:] = gymapi.DOF_MODE_EFFORT
        dp["stiffness"][:] = 0.0
        dp["damping"][:] = 0.0
        gym.set_actor_dof_properties(env, grip, dp)
        st = gym.get_actor_dof_states(env, grip, gymapi.STATE_ALL)
        st["pos"][:] = 0.04; st["vel"][:] = 0.0          # fingers open
        gym.set_actor_dof_states(env, grip, st, gymapi.STATE_ALL)
        envs.append(env); objs.append(obj); grips.append(grip)

    obj_home = None
    def step(k, effort=None, pin=False):
        for _ in range(k):
            if effort is not None:
                for env, grip in zip(envs, grips):
                    gym.apply_actor_dof_efforts(env, grip, effort)
            if pin and obj_home is not None:                # kinematic hold of object
                for (env, obj), st0 in zip(zip(envs, objs), obj_home):
                    gym.set_actor_rigid_body_states(env, obj, st0, gymapi.STATE_ALL)
            gym.simulate(sim); gym.fetch_results(sim, True)

    close_eff = np.array([-SQUEEZE, -SQUEEZE], dtype=np.float32)   # negative effort closes both
    if MODE == "lift":
        # capture object home so gravity doesn't drop it before the fingers close
        obj_home = [gym.get_actor_rigid_body_states(env, obj, gymapi.STATE_ALL).copy()
                    for env, obj in zip(envs, objs)]
    step(10, pin=(MODE == "lift"))                        # settle (fingers open)
    step(CLOSE_STEPS, effort=close_eff, pin=(MODE == "lift"))   # squeeze shut, object pinned

    # record held pose (deep-copy scalars: a structured-array record is a live view)
    ref = []
    for env, obj in zip(envs, objs):
        p = gym.get_actor_rigid_body_states(env, obj, gymapi.STATE_POS)["pose"]["p"][0]
        ref.append((float(p["x"]), float(p["y"]), float(p["z"])))

    maxdist = [0.0] * len(envs)
    if MODE == "lift":
        # SE3-DiF-style: release the object and let gravity load the grasp; a held object
        # stays, a mis-grasped one falls away. Score displacement from the held pose.
        step(LIFT_STEPS, effort=close_eff)
        for k, (env, obj) in enumerate(zip(envs, objs)):
            p = gym.get_actor_rigid_body_states(env, obj, gymapi.STATE_POS)["pose"]["p"][0]
            maxdist[k] = np.sqrt((float(p["x"])-ref[k][0])**2 + (float(p["y"])-ref[k][1])**2
                                 + (float(p["z"])-ref[k][2])**2)
    else:
        # SHAKE: impulse the object in 6 directions (hand fixed -> relativity); keep squeezing.
        for dvec in [(VSHAKE,0,0), (-VSHAKE,0,0), (0,VSHAKE,0), (0,-VSHAKE,0),
                     (0,0,VSHAKE), (0,0,-VSHAKE)]:
            for env, obj in zip(envs, objs):
                stt = gym.get_actor_rigid_body_states(env, obj, gymapi.STATE_ALL)
                stt["vel"]["linear"]["x"] = dvec[0]
                stt["vel"]["linear"]["y"] = dvec[1]
                stt["vel"]["linear"]["z"] = dvec[2]
                gym.set_actor_rigid_body_states(env, obj, stt, gymapi.STATE_ALL)
            step(SHAKE_STEPS, effort=close_eff)
            for k, (env, obj) in enumerate(zip(envs, objs)):
                p = gym.get_actor_rigid_body_states(env, obj, gymapi.STATE_POS)["pose"]["p"][0]
                dist = np.sqrt((float(p["x"])-ref[k][0])**2 + (float(p["y"])-ref[k][1])**2
                               + (float(p["z"])-ref[k][2])**2)
                maxdist[k] = max(maxdist[k], dist)
    succ = sum(int(md < THRESH) for md in maxdist)

    if os.environ.get("DEBUG_GRIP") == "1":
        gaps = []
        for env, grip in zip(envs, grips):
            stg = gym.get_actor_dof_states(env, grip, gymapi.STATE_POS)
            gaps.append(float(stg["pos"][0]) + float(stg["pos"][1]))
        fg = [g2 for g2, md in zip(gaps, maxdist) if md >= THRESH]
        sg = [g2 for g2, md in zip(gaps, maxdist) if md < THRESH]
        def h(a): return "n=%d air(<4mm)=%d partial=%d mean=%.1fmm" % (
            len(a), sum(x < 0.004 for x in a), sum(x >= 0.004 for x in a),
            1000*np.mean(a) if a else 0)
        print(f"  [grip] FAIL {h(fg)} | SUCC {h(sg)}", flush=True)

    results[meshes[i]] = {"succ": succ, "n": n}
    if MASK_OUT:
        masks[f"m{i}"] = np.array([md < THRESH for md in maxdist], dtype=bool)
    succ_total += succ; n_total += n
    print(f"[{i+1}/{I}] {meshes[i]}: {succ}/{n}  (running {100.0*succ_total/max(n_total,1):.1f}%)", flush=True)
    gym.destroy_sim(sim)

results["_total"] = {"succ": succ_total, "n": n_total,
                     "rate": 100.0 * succ_total / max(n_total, 1)}
with open(OUT, "w") as f:
    json.dump(results, f, indent=1)
if MASK_OUT:
    np.savez(MASK_OUT, **masks)      # per-instance boolean success mask (ReQFlow filtering)
    print(f"MASK saved -> {MASK_OUT}", flush=True)
print(f"SUCCESS_RATE {results['_total']['rate']:.2f}%  -> {OUT}", flush=True)
