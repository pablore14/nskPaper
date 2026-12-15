import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

from src.config import (
    ASTEROID_AXES_M,
    ASTEROID_OMEGA,
    KM2M,
    M2KM,
    MASCON_FRACTIONS,
    MASCON_MU_TOTAL,
    MASCON_POSITIONS_KM,
    MU_ASTEROID_M3_S2,
    PROJECT_ROOT,
    R0_NOMINAL,
    T_FINAL,
    V_REF,
)
from src.propagators.events import (make_ellipsoid_event, make_rmax_event)
from src.propagators.integrator_scipy import integrate3D_scipy
from src.utils.ellipsoidShape import Ellipsoid


# ============================================================
# Helper functions
# ============================================================

# Functions required by cartesian2oe
def nu2E(nu, e):
    return 2*np.arctan(np.tan(nu/2)/np.sqrt((1+e)/(1-e)))

def E2M(E, e):
    return E - e*np.sin(E)

# Cartesian to orbital elements
def cartesian2oe(pos: np.ndarray,
                 vel: np.ndarray,
                 mu:  float) -> np.ndarray:
    r = np.linalg.norm(pos)
    v = np.linalg.norm(vel)
    h = np.cross(pos, vel)
    h_norm = np.linalg.norm(h)
    e_vec = (np.cross(vel,h) - (mu/r)*pos) / mu
    e = np.linalg.norm(e_vec)
    eps = v**2/2 - mu/r
    a = -mu / (2*eps)
    # True anomaly
    cos_nu = np.dot(e_vec, pos)/(e*r) if e != 0 else 1.0
    nu = np.arccos(np.clip(cos_nu, -1, 1))
    if np.dot(pos, vel) < 0:
        nu = 2*np.pi - nu
    E = nu2E(nu, e)
    M = E2M(E, e)
    k_R = np.array([0,0,1])
    cos_inc = np.dot(h, k_R)/h_norm
    inc = np.arccos(np.clip(cos_inc, -1, 1))
    n = np.cross(k_R, h)
    n_norm = np.linalg.norm(n)
    if n_norm != 0:
        n /= n_norm
    else:
        n = np.array([1,0,0])
    cos_RAAN = n[0]
    RAAN = np.arccos(np.clip(cos_RAAN, -1, 1))
    if n[1] < 0:
        RAAN = 2*np.pi - RAAN
    cos_omega = np.dot(e_vec, n)/e if e != 0 else 1.0
    omega = np.arccos(np.clip(cos_omega, -1, 1))
    if e_vec[2] < 0:
        omega = 2*np.pi - omega
    oe = np.array([a, e, inc, RAAN, omega, M])
    return oe


# ============================================================
# Constants
# ============================================================

asteroid_dict = {
    'mascon': {
        'muM': MASCON_FRACTIONS * MASCON_MU_TOTAL,
        'xyzM': MASCON_POSITIONS_KM * KM2M
    },
    'xyzM': MASCON_POSITIONS_KM * KM2M,
    'omega': ASTEROID_OMEGA,
    'axes': ASTEROID_AXES_M
}

mu = MU_ASTEROID_M3_S2

shape = Ellipsoid(asteroid_dict['axes'])

r_ad, v_ad, t_ad = 1, 1, 1
c = (t_ad, r_ad, v_ad)


# ============================================================
# Reference circular orbit
# ============================================================

r_ref = R0_NOMINAL.copy()
v_ref = np.array([-V_REF, 0, 0])   # tangential circular velocity


# ============================================================
# Dataset parameters
# ============================================================

N = 2000
sphere_radius = 3*KM2M
tf = T_FINAL
np.random.seed(0)


# ============================================================
# Events
# ============================================================

event_collision = make_ellipsoid_event(shape.axes/r_ad)
event_escape = make_rmax_event(r_max=50*KM2M/r_ad)
events = [event_collision, event_escape]


# ============================================================
# Storage
# ============================================================

T_list = []
X_list = []
collision_flags = []
escape_flags = []
x0_samples = []


# ============================================================
# Propagation loop
# ============================================================

for i in range(N):
    ## Small random position displacement
    d = np.random.normal(size=3)
    d /= np.linalg.norm(d)
    rho = sphere_radius * np.random.rand()**(1/3)
    # theta = np.random.uniform(0, 2*np.pi)
    # rho   = 3*KM2M * np.sqrt(np.random.rand())
    # dx = rho * np.cos(theta)
    # dy = rho * np.sin(theta)
    
    pos_N = r_ref + rho * d
    vel_N = v_ref.copy()
    
    

    # Planet-fixed frame
    pos_P = pos_N
    vel_P = vel_N - np.cross(asteroid_dict['omega'], pos_P)

    x0 = np.hstack((pos_P, vel_P))
    x0_samples.append(x0)

    # Adimensionalize
    x0_ad = np.hstack((x0[:3]/r_ad, x0[3:6]/v_ad))
    tf_ad = tf / t_ad

    # Integrate
    T, X, event_flags, te, xe = integrate3D_scipy(
        x0_ad.tolist(),
        tf_ad,
        asteroid_dict=asteroid_dict,
        c=c,
        N=1000,
        events=events
    )

    T_list.append(T)
    X_list.append(X)
    collision_flags.append(event_flags[0])
    escape_flags.append(event_flags[1])

    if i % 100 == 0:
        print(f"Sample {i} done")


# ============================================================
# Convert x0 to orbital elements
# ============================================================

oe_samples = []

for x0 in x0_samples:
    pos = x0[:3]
    vel = x0[3:6] + np.cross(asteroid_dict['omega'], pos)  # back to inertial
    oe = cartesian2oe(pos, vel, mu)
    oe_samples.append(oe)

oe_samples = np.array(oe_samples)


# ============================================================
# Results dictionary
# ============================================================

results_dict = {
    'asteroid': asteroid_dict,
    'oe0': oe_samples,
    'T': T_list,
    'X': X_list,
    'collision': collision_flags,
    'escape': escape_flags
}

output_path = (
    Path(PROJECT_ROOT)
    / "data"
    / "test_data_local_same_velocity.pkl"
)
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("wb") as f:
    pickle.dump(results_dict, f)
print(f"\nDataset saved to {output_path}")


# ============================================================
# Stats
# ============================================================

n_coll = sum(collision_flags)
n_esc = sum(escape_flags)
n_stable = N - n_coll - n_esc

print("\nResults:")
print("Collisions:", n_coll)
print("Escapes:", n_esc)
print("Stable:", n_stable)


# ============================================================
# 3D visualization (equal axes)
# ============================================================

x0 = np.array(x0_samples)

fig = plt.figure(figsize=(8,7))
ax = fig.add_subplot(111, projection='3d')

# Plot trajectories
for X, coll, esc in zip(X_list, collision_flags, escape_flags):
    X = np.array(X)
    x = X[:,0]*r_ad*M2KM
    y = X[:,1]*r_ad*M2KM
    z = X[:,2]*r_ad*M2KM
    if coll:
        ax.plot(x, y, z, 'r', alpha=0.4)
    elif esc:
        ax.plot(x, y, z, 'g', alpha=0.4)
    else:
        ax.plot(x, y, z, 'b', alpha=0.4)

# Plot initial cloud
ax.scatter(x0[:,0]*M2KM,
           x0[:,1]*M2KM,
           x0[:,2]*M2KM,
           s=12,
           label='Initial cloud')

# Plot ellipsoid
shape.plot3D(ax, scale=M2KM)

# Labels and title
ax.set_xlabel("x [km]")
ax.set_ylabel("y [km]")
ax.set_zlabel("z [km]")
ax.set_title("Local trajectories from tiny spherical cloud")

# Equal axes
all_points = np.vstack([x0[:,0:3]*M2KM] + [np.array(X)[:,0:3]*r_ad*M2KM for X in X_list])
lims = [all_points.min(), all_points.max()]
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_zlim(lims)
ax.set_box_aspect([1,1,1])

# Legend and grid
ax.legend()
ax.grid(True)

plt.tight_layout()
plot_path = output_path.with_suffix(".png")
fig.savefig(plot_path, dpi=150)
plt.close(fig)
print(f"Trajectory plot saved to {plot_path}")