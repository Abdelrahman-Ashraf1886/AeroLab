
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider, CheckButtons, RadioButtons, Button


# =============================================================================
# 1. STANDARD ATMOSPHERE MODEL (ISA, 0 to 12,000 m)
# =============================================================================
def isa_atmosphere(altitude_m):
    """
    Compute air temperature (K), static pressure (Pa), density (kg/m^3),
    dynamic viscosity (Pa*s), and kinematic viscosity (m^2/s) using ISA.
    """
    h = np.clip(altitude_m, 0.0, 12000.0)
    T0 = 288.15
    p0 = 101325.0
    L = 0.0065
    R_gas = 287.05
    g0 = 9.80665

    if h <= 11000.0:
        T = T0 - L * h
        p = p0 * (T / T0) ** (g0 / (R_gas * L))
    else:
        T_11 = T0 - L * 11000.0
        p_11 = p0 * (T_11 / T0) ** (g0 / (R_gas * L))
        T = T_11
        p = p_11 * np.exp(-g0 * (h - 11000.0) / (R_gas * T_11))

    rho = p / (R_gas * T)
    mu_dyn = 1.716e-5 * ((T / 273.15) ** 1.5) * (273.15 + 110.4) / (T + 110.4)
    nu = mu_dyn / rho
    return T, p, rho, mu_dyn, nu


# =============================================================================
# 2. CONFORMAL JOUKOWSKY AIRFOIL GEOMETRY & MAPPING
# =============================================================================
def build_airfoil_and_map(c=0.25, mu=-0.02 + 0.022j):
    """Exact Joukowsky airfoil geometry and circle-plane parameters."""
    R = abs(c - mu)
    beta = np.arcsin(np.imag(mu) / R)

    theta = np.linspace(0, 2 * np.pi, 320)
    zeta_af = mu + R * np.exp(1j * theta)
    z_af = zeta_af + (c**2) / zeta_af

    z_pivot = -0.125 * c
    z_af_body = z_af - z_pivot
    chord_actual = np.max(np.real(z_af_body)) - np.min(np.real(z_af_body))
    return c, mu, R, beta, z_pivot, z_af_body, chord_actual


def inverse_joukowsky(z_body, c, mu):
    """Exact inverse Joukowsky map to the exterior of the circle centered at mu."""
    disc = np.sqrt(z_body**2 - 4.0 * c**2 + 0j)
    z1 = 0.5 * (z_body + disc)
    z2 = 0.5 * (z_body - disc)

    use_z1 = np.abs(z1 - mu) >= np.abs(z2 - mu)
    zeta = np.where(use_z1, z1, z2)

    # One Newton-Raphson polish step for clean surface streamlines
    f = zeta + (c**2) / zeta - z_body
    fp = 1.0 - (c**2) / (zeta**2)
    fp_safe = np.where(np.abs(fp) < 1e-4, 1e-4 + 0j, fp)
    return zeta - f / fp_safe


# =============================================================================
# 3. FLOW FIELD SOLVER (AIRFOIL & 2D CYLINDER)
# =============================================================================
def eval_flow_fields(
    x, y, shape, aoa_deg, U_inf, t_sim, c, mu, R, beta, z_pivot,
    R_cyl=0.30, return_potentials=False
):
    if shape == 'Airfoil':
        return _eval_airfoil(
            x, y, aoa_deg, U_inf, t_sim, c, mu, R, beta, z_pivot, return_potentials
        )
    return _eval_cylinder(x, y, U_inf, t_sim, R_cyl, return_potentials)


def _eval_airfoil(x, y, aoa_deg, U_inf, t_sim, c, mu, R, beta, z_pivot, return_potentials):
    alpha = np.deg2rad(aoa_deg)
    rot_to_body = np.exp(1j * alpha)
    rot_to_world = np.exp(-1j * alpha)

    z_body = (x + 1j * y) * rot_to_body + z_pivot
    zeta = inverse_joukowsky(z_body, c, mu)
    d_zeta = zeta - mu
    r_zeta = np.abs(d_zeta)

    inside = r_zeta < (R * 1.005)
    d_zeta_safe = np.where(inside, R * np.exp(1j * np.angle(d_zeta)), d_zeta)
    zeta_safe = mu + d_zeta_safe

    # Smooth circulation drop past stall (~13.5 deg)
    stall_blend = 1.0 / (1.0 + np.exp(-0.75 * (abs(aoa_deg) - 13.5)))
    Gamma = 4.0 * np.pi * U_inf * R * np.sin(alpha + beta) * (1.0 - 0.65 * stall_blend)

    dW_dzeta = (
        U_inf * (np.exp(-1j * alpha) - (R**2 * np.exp(1j * alpha)) / (d_zeta_safe**2))
        + (1j * Gamma / (2.0 * np.pi)) / d_zeta_safe
    )
    dz_dzeta = 1.0 - (c**2) / (zeta_safe**2)
    dz_dzeta = np.where(
        np.abs(dz_dzeta) < 0.05, 0.05 * np.exp(1j * np.angle(dz_dzeta)), dz_dzeta
    )

    vel_world = np.conj(dW_dzeta / dz_dzeta) * rot_to_world
    u = np.real(vel_world)
    v = np.imag(vel_world)

    wall_damp = np.tanh((np.maximum(0.0, (r_zeta - R) / (0.16 * R))) ** 1.5)

    phi = psi = omega_z = rot_mask = branch_mask = None
    if return_potentials:
        W = (
            U_inf * (d_zeta_safe * np.exp(-1j * alpha) + (R**2 * np.exp(1j * alpha)) / d_zeta_safe)
            + (1j * Gamma / (2.0 * np.pi)) * np.log(d_zeta_safe / R)
        )
        phi = np.real(W)
        psi = np.imag(W)
        omega_z = np.zeros_like(u)
        rot_mask = np.zeros_like(inside, dtype=bool)
        theta_d = np.angle(d_zeta_safe)
        branch_mask = (np.abs(theta_d) > (np.pi - 0.14)) & (np.abs(Gamma) > 1e-3)

    # Separated wake & alternating Lamb-Oseen vortices when separating/stalled
    if abs(aoa_deg) >= 9.5:
        sgn = np.sign(aoa_deg)
        strength = min(1.0, (abs(aoa_deg) - 9.5) / 10.0)

        le_world = (-2.0 * c - z_pivot) * rot_to_world
        te_world = (2.0 * c - z_pivot) * rot_to_world
        le_x, le_y = np.real(le_world), np.imag(le_world)
        te_x, te_y = np.real(te_world), np.imag(te_world)

        dx_wake = x - (le_x + 0.08)
        in_wake_x = np.clip(dx_wake / 0.25, 0.0, 1.0) * np.exp(
            -np.maximum(0.0, dx_wake - 1.2) / 1.4
        )
        wake_center_y = le_y + sgn * (0.12 + 0.08 * np.maximum(0.0, dx_wake))
        wake_half_h = 0.14 + 0.16 * np.maximum(0.0, dx_wake)
        wake_mask = in_wake_x * np.exp(-((y - wake_center_y) / wake_half_h) ** 2)

        u *= (1.0 - 0.58 * strength * wake_mask * wall_damp)
        v *= (1.0 - 0.45 * strength * wake_mask * wall_damp)

        uv = np.zeros_like(u)
        vv = np.zeros_like(v)
        om = np.zeros_like(u) if return_potentials else None

        period = 2.4
        n_pairs = 3
        for k in range(n_pairs):
            wobble = 0.03 * np.sin(1.9 * t_sim + k * 2.1)

            # Upper leading-edge vortex (CW when AoA > 0)
            p_u = ((t_sim * 0.66 + k * period / n_pairs) % period) / period
            vx_u = le_x + 0.14 + p_u * 2.15
            vy_u = le_y + sgn * (0.10 + 0.16 * np.sin(np.pi * p_u) + wobble)
            dx_u, dy_u = x - vx_u, y - vy_u
            rv2_u = dx_u**2 + dy_u**2
            rc_u = 0.075 + 0.24 * p_u
            g_u = sgn * strength * (-1.60 * U_inf) * (np.sin(np.pi * p_u) ** 0.65)
            exp_u = np.exp(-rv2_u / (rc_u**2))
            fac_u = (g_u / (2.0 * np.pi * np.maximum(rv2_u, 1e-5))) * (1.0 - exp_u)
            uv -= fac_u * dy_u
            vv += fac_u * dx_u
            if return_potentials:
                om += (g_u / (np.pi * rc_u**2)) * exp_u

            # Lower trailing-edge vortex (CCW when AoA > 0)
            p_l = ((t_sim * 0.66 + (k + 0.5) * period / n_pairs) % period) / period
            vx_l = te_x + 0.06 + p_l * 1.65
            vy_l = te_y - sgn * (0.04 + 0.08 * np.sin(np.pi * p_l) - wobble)
            dx_l, dy_l = x - vx_l, y - vy_l
            rv2_l = dx_l**2 + dy_l**2
            rc_l = 0.07 + 0.20 * p_l
            g_l = sgn * strength * (1.05 * U_inf) * (np.sin(np.pi * p_l) ** 0.65)
            exp_l = np.exp(-rv2_l / (rc_l**2))
            fac_l = (g_l / (2.0 * np.pi * np.maximum(rv2_l, 1e-5))) * (1.0 - exp_l)
            uv -= fac_l * dy_l
            vv += fac_l * dx_l
            if return_potentials:
                om += (g_l / (np.pi * rc_l**2)) * exp_l

        u += wall_damp * uv
        v += wall_damp * vv
        if return_potentials:
            omega_z = wall_damp * om
            rot_mask = (np.abs(omega_z) > 0.35 * U_inf) | (wake_mask > 0.25)

    u = np.where(inside, 0.0, np.clip(u, -2.5 * U_inf, 2.5 * U_inf))
    v = np.where(inside, 0.0, np.clip(v, -2.5 * U_inf, 2.5 * U_inf))

    if return_potentials:
        phi = np.where(inside | branch_mask, np.nan, phi)
        psi = np.where(inside, np.nan, psi)
        omega_z = np.where(inside, np.nan, omega_z)
        return u, v, inside, phi, psi, omega_z, rot_mask, Gamma
    return u, v, inside


def _eval_cylinder(x, y, U_inf, t_sim, R, return_potentials):
    """
    2D Circular Cylinder (Uniform Flow + Doublet) with Kármán Vortex Street:
      vr = U_inf * (1 - R^2 / r^2) * cos(theta)
      vt = -U_inf * (1 + R^2 / r^2) * sin(theta)
    """
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    inside = r < (R * 1.005)
    r_safe = np.where(inside, R, r)

    vr = U_inf * (1.0 - (R**2) / (r_safe**2)) * np.cos(theta)
    vt = -U_inf * (1.0 + (R**2) / (r_safe**2)) * np.sin(theta)
    u = vr * np.cos(theta) - vt * np.sin(theta)
    v = vr * np.sin(theta) + vt * np.cos(theta)

    wall_damp = np.tanh((np.maximum(0.0, (r_safe - R) / (0.18 * R))) ** 1.5)

    phi = psi = omega_z = rot_mask = None
    if return_potentials:
        phi = U_inf * (r_safe + (R**2) / r_safe) * np.cos(theta)
        psi = U_inf * (r_safe - (R**2) / r_safe) * np.sin(theta)
        omega_z = np.zeros_like(u)
        rot_mask = np.zeros_like(inside, dtype=bool)

    # Wake momentum deficit behind cylinder
    dx_w = x - 0.1 * R
    in_w = np.clip(dx_w / (0.5 * R), 0.0, 1.0) * np.exp(-np.maximum(0.0, dx_w - 1.2) / 1.8)
    wake_h = R * (1.0 + 0.35 * np.maximum(0.0, dx_w))
    wake_mask = in_w * np.exp(-(y / wake_h) ** 2)
    u *= (1.0 - 0.55 * wake_mask * wall_damp)
    v *= (1.0 - 0.35 * wake_mask * wall_damp)

    # Staggered alternating von Kármán Vortex Street (CW upper, CCW lower)
    uv = np.zeros_like(u)
    vv = np.zeros_like(v)
    om = np.zeros_like(u) if return_potentials else None
    period = 2.4
    for k in range(3):
        p_u = ((t_sim * 0.65 + k * period / 3.0) % period) / period
        vx_u = 0.85 * R + p_u * 2.15
        vy_u = 0.72 * R + 0.06 * np.sin(2.0 * np.pi * p_u)
        dx_u, dy_u = x - vx_u, y - vy_u
        rv2_u = dx_u**2 + dy_u**2
        rc_u = 0.08 + 0.22 * p_u
        g_u = -1.45 * U_inf * (np.sin(np.pi * p_u) ** 0.6)
        exp_u = np.exp(-rv2_u / (rc_u**2))
        fac_u = (g_u / (2.0 * np.pi * np.maximum(rv2_u, 1e-5))) * (1.0 - exp_u)
        uv -= fac_u * dy_u
        vv += fac_u * dx_u
        if return_potentials:
            om += (g_u / (np.pi * rc_u**2)) * exp_u

        p_l = ((t_sim * 0.65 + (k + 0.5) * period / 3.0) % period) / period
        vx_l = 0.85 * R + p_l * 2.15
        vy_l = -0.72 * R - 0.06 * np.sin(2.0 * np.pi * p_l)
        dx_l, dy_l = x - vx_l, y - vy_l
        rv2_l = dx_l**2 + dy_l**2
        rc_l = 0.08 + 0.22 * p_l
        g_l = 1.45 * U_inf * (np.sin(np.pi * p_l) ** 0.6)
        exp_l = np.exp(-rv2_l / (rc_l**2))
        fac_l = (g_l / (2.0 * np.pi * np.maximum(rv2_l, 1e-5))) * (1.0 - exp_l)
        uv -= fac_l * dy_l
        vv += fac_l * dx_l
        if return_potentials:
            om += (g_l / (np.pi * rc_l**2)) * exp_l

    u += wall_damp * uv
    v += wall_damp * vv
    u = np.where(inside, 0.0, np.clip(u, -2.5 * U_inf, 2.5 * U_inf))
    v = np.where(inside, 0.0, np.clip(v, -2.5 * U_inf, 2.5 * U_inf))

    if return_potentials:
        omega_z = np.where(inside, np.nan, wall_damp * om)
        rot_mask = (np.abs(np.nan_to_num(omega_z)) > 0.35 * U_inf) | (wake_mask > 0.25)
        phi = np.where(inside, np.nan, phi)
        psi = np.where(inside, np.nan, psi)
        return u, v, inside, phi, psi, omega_z, rot_mask, 0.0
    return u, v, inside


def compute_stagnation_point(shape, aoa_deg, c, mu, R, beta, z_pivot, R_cyl=0.30):
    if shape == 'Airfoil':
        alpha = np.deg2rad(aoa_deg)
        rot_to_world = np.exp(-1j * alpha)
        stall_blend = 1.0 / (1.0 + np.exp(-0.75 * (abs(aoa_deg) - 13.5)))
        eff_sin = np.clip(np.sin(alpha + beta) * (1.0 - 0.65 * stall_blend), -1.0, 1.0)
        theta_stag = np.pi + alpha + np.arcsin(eff_sin)
        zeta_s = mu + R * np.exp(1j * theta_stag)
        z_s_world = ((zeta_s + (c**2) / zeta_s) - z_pivot) * rot_to_world
        return np.real(z_s_world), np.imag(z_s_world)
    return -R_cyl, 0.0


# =============================================================================
# 4. MAIN INTERACTIVE APPLICATION
# =============================================================================
def main():
    c, mu, R, beta, z_pivot, z_af_body, chord_m = build_airfoil_and_map()
    R_cyl = 0.30
    diam_cyl = 2.0 * R_cyl

    x_min, x_max = -1.2, 2.2
    y_min, y_max = -0.95, 0.95

    nx_g, ny_g = 110, 64
    GX, GY = np.meshgrid(np.linspace(x_min, x_max, nx_g), np.linspace(y_min, y_max, ny_g))

    n_particles = 420
    tail_len = 10
    rng = np.random.default_rng(7)
    px = rng.uniform(x_min, x_max, n_particles)
    py = rng.uniform(y_min, y_max, n_particles)
    hist_x = np.repeat(px[:, None], tail_len, axis=1)
    hist_y = np.repeat(py[:, None], tail_len, axis=1)

    state = {
        'shape': 'Airfoil',
        'aoa': 6.0,
        'u_inf': 25.0,
        'alt_m': 0.0,
        't': 0.0,
        'show_psi': False,
        'show_phi': False,
        'show_stag': True,
    }

    # Single active pinned point
    active_pin = {'pt': None, 'dot': None, 'txt': None}

    fig, ax = plt.subplots(figsize=(12.6, 7.6), facecolor='#0b0e14')
    ax.set_facecolor('#0b0e14')
    plt.subplots_adjust(left=0.03, right=0.76, top=0.91, bottom=0.22)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])

    body_patch, = ax.fill([], [], facecolor='#1e2430', edgecolor='#e2e8f0', linewidth=1.6, zorder=10)
    stag_dot, = ax.plot([], [], 'o', color='#facc15', markeredgecolor='#0b0e14', markersize=7.5, zorder=12)

    segments = np.zeros((n_particles, tail_len, 2))
    lc = LineCollection(segments, colors='#7dd3fc', linewidths=1.05, alpha=0.82, zorder=5)
    ax.add_collection(lc)

    heads, = ax.plot(px, py, 'o', color='#f0f9ff', markersize=1.9, alpha=0.9, zorder=6)
    title_obj = ax.set_title('', color='#f8fafc', fontsize=12.4, fontweight='bold', pad=10)

    telem_text = fig.text(
        0.78, 0.45, '', color='#e2e8f0', fontsize=8.5, family='monospace',
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.55', facecolor='#111827', edgecolor='#334155')
    )

    probe_text = fig.text(
        0.04, 0.015,
        'Left-click anywhere to inspect a point (u, v, |V|, φ, ψ, ωz) | Use Clear Point to remove',
        color='#cbd5e1', fontsize=8.8, family='monospace',
    )

    contours = {'psi': None, 'phi': None}

    def clear_pin(_event=None):
        if active_pin['dot'] is not None:
            active_pin['dot'].remove()
            active_pin['dot'] = None
        if active_pin['txt'] is not None:
            active_pin['txt'].remove()
            active_pin['txt'] = None
        active_pin['pt'] = None
        probe_text.set_text(
            'Left-click anywhere to inspect a point (u, v, |V|, φ, ψ, ωz) | Use Clear Point to remove'
        )

    def clear_contours():
        for key in ('psi', 'phi'):
            if contours[key] is not None:
                for coll in getattr(contours[key], 'collections', [contours[key]]):
                    try:
                        coll.remove()
                    except Exception:
                        pass
                contours[key] = None

    def redraw_flow_net():
        clear_contours()
        if not (state['show_psi'] or state['show_phi']):
            return
        U_inf = state['u_inf']
        _, _, _, phi_g, psi_g, _, rot_mask, _ = eval_flow_fields(
            GX, GY, state['shape'], state['aoa'], U_inf, state['t'],
            c, mu, R, beta, z_pivot, R_cyl, return_potentials=True
        )
        if state['show_psi']:
            contours['psi'] = ax.contour(
                GX, GY, psi_g, levels=np.linspace(-1.05 * U_inf, 1.05 * U_inf, 25),
                colors='#38bdf8', linewidths=0.75, alpha=0.55, zorder=3
            )
        if state['show_phi']:
            phi_masked = np.where(rot_mask, np.nan, phi_g)
            contours['phi'] = ax.contour(
                GX, GY, phi_masked, levels=np.linspace(-1.6 * U_inf, 2.4 * U_inf, 28),
                colors='#f87171', linestyles='dashed', linewidths=0.72, alpha=0.60, zorder=3
            )

    # --- Controls ---
    ax_aoa = plt.axes([0.21, 0.145, 0.43, 0.028], facecolor='#1e293b')
    sld_aoa = Slider(ax_aoa, 'Angle of Attack (°)  ', -18.0, 25.0, valinit=state['aoa'], valstep=0.5, color='#38bdf8')
    sld_aoa.label.set_color('#e2e8f0')
    sld_aoa.valtext.set_color('#e2e8f0')

    ax_vel = plt.axes([0.21, 0.100, 0.43, 0.028], facecolor='#1e293b')
    sld_vel = Slider(ax_vel, 'Wind Speed (m/s)     ', 5.0, 80.0, valinit=state['u_inf'], valstep=1.0, color='#34d399')
    sld_vel.label.set_color('#e2e8f0')
    sld_vel.valtext.set_color('#e2e8f0')

    ax_alt = plt.axes([0.21, 0.055, 0.43, 0.028], facecolor='#1e293b')
    sld_alt = Slider(ax_alt, 'Altitude (m)         ', 0.0, 12000.0, valinit=state['alt_m'], valstep=250.0, color='#a78bfa')
    sld_alt.label.set_color('#e2e8f0')
    sld_alt.valtext.set_color('#e2e8f0')

    ax_radio = plt.axes([0.78, 0.74, 0.20, 0.15], facecolor='#111827')
    rad_shape = RadioButtons(ax_radio, ('Airfoil', 'Cylinder'), active=0)
    for lbl in rad_shape.labels:
        lbl.set_color('#e2e8f0')
        lbl.set_fontsize(9.2)

    ax_chk = plt.axes([0.78, 0.55, 0.20, 0.17], facecolor='#111827')
    chk = CheckButtons(
        ax_chk,
        ['Streamlines (ψ)', 'Equipotential (φ)', 'Stagnation Pt'],
        [state['show_psi'], state['show_phi'], state['show_stag']],
    )
    for lbl in chk.labels:
        lbl.set_color('#e2e8f0')
        lbl.set_fontsize(8.8)

    # Clear Point button
    ax_clr = plt.axes([0.78, 0.48, 0.20, 0.048])
    btn_clr = Button(ax_clr, 'Clear Point', color='#1e293b', hovercolor='#334155')
    btn_clr.label.set_color('#f8fafc')
    btn_clr.label.set_fontsize(9.2)
    btn_clr.on_clicked(clear_pin)

    def format_point_readout(x_val, y_val, prefix=''):
        xp, yp = np.array([x_val]), np.array([y_val])
        u_p, v_p, in_p, phi_p, psi_p, om_p, rot_p, _ = eval_flow_fields(
            xp, yp, state['shape'], state['aoa'], state['u_inf'], state['t'],
            c, mu, R, beta, z_pivot, R_cyl, return_potentials=True
        )
        if in_p[0]:
            return f'{prefix}({x_val:+.2f}, {y_val:+.2f}) | Inside solid {state["shape"].lower()}'
        spd = np.hypot(u_p[0], v_p[0])
        phi_s = f'{phi_p[0]:+.2f}' if (not rot_p[0] and np.isfinite(phi_p[0])) else 'N/A (ω≠0)'
        return (
            f'{prefix}({x_val:+.2f}, {y_val:+.2f}) | u={u_p[0]:+.1f} v={v_p[0]:+.1f} m/s '
            f'|V|={spd:.1f} | φ={phi_s} ψ={psi_p[0]:+.2f} ωz={om_p[0]:+.1f}'
        )

    def update_state():
        T, p_stat, rho, _, nu = isa_atmosphere(state['alt_m'])
        U_inf = state['u_inf']
        q_dyn = 0.5 * rho * U_inf**2
        shp = state['shape']

        if shp == 'Airfoil':
            Re = U_inf * chord_m / nu
            stall_blend = 1.0 / (1.0 + np.exp(-0.75 * (abs(state['aoa']) - 13.5)))
            Gamma = 4.0 * np.pi * U_inf * R * np.sin(np.deg2rad(state['aoa']) + beta) * (1.0 - 0.65 * stall_blend)
            L_prime = rho * U_inf * Gamma
            CL = L_prime / max(q_dyn * chord_m, 1e-6)

            z_w = z_af_body * np.exp(-1j * np.deg2rad(state['aoa']))
            body_patch.set_xy(np.column_stack([np.real(z_w), np.imag(z_w)]))

            flow_str = (
                'STALLED (Vortex Shedding)' if abs(state['aoa']) >= 13.5
                else ('Flow Separating' if abs(state['aoa']) >= 9.5 else 'Attached Flow')
            )
            title_obj.set_text(
                f"Airfoil | α={state['aoa']:.1f}° | U∞={U_inf:.0f} m/s | Alt={state['alt_m']:.0f} m | {flow_str}"
            )
            perf_block = (
                f"PERFORMANCE EQUATIONS\n"
                f"  q∞ = ½ρU∞² = {q_dyn:6.1f} Pa\n"
                f"  Re = U∞c/ν = {Re:6.2e}\n"
                f"  Γ  = 4πU∞R sin(α+β)\n"
                f"     = {Gamma:6.2f} m²/s\n"
                f"  L' = ρU∞Γ  = {L_prime:6.1f} N/m\n"
                f"  CL = L'/(q∞c) = {CL:5.3f}"
            )
        else:
            Re = U_inf * diam_cyl / nu
            th = np.linspace(0, 2 * np.pi, 180)
            body_patch.set_xy(np.column_stack([R_cyl * np.cos(th), R_cyl * np.sin(th)]))
            Cd_est = 1.20 if Re < 3e5 else 0.35
            D_est = q_dyn * diam_cyl * Cd_est
            title_obj.set_text(
                f"2D Cylinder | U∞={U_inf:.0f} m/s | Alt={state['alt_m']:.0f} m | Kármán Vortex Street"
            )
            perf_block = (
                f"PERFORMANCE EQUATIONS\n"
                f"  q∞ = ½ρU∞² = {q_dyn:6.1f} Pa\n"
                f"  Re = U∞D/ν = {Re:6.2e}\n"
                f"  Cd ≈ {Cd_est:.2f} (from Re)\n"
                f"  D' = q∞·D·Cd = {D_est:6.1f} N/m\n"
                f"  Vmax = 2.0·U∞ (top)"
            )

        if state['show_stag']:
            sx, sy = compute_stagnation_point(shp, state['aoa'], c, mu, R, beta, z_pivot, R_cyl)
            stag_dot.set_data([sx], [sy])
        else:
            stag_dot.set_data([], [])

        telem_text.set_text(
            f"AIR DENSITY & ISA\n"
            f"  ρ (now) : {rho:6.4f} kg/m³\n"
            f"  T       : {T:6.1f} K\n"
            f"  p       : {p_stat/1000:6.1f} kPa\n"
            f"  ν       : {nu:6.2e} m²/s\n\n"
            f"{perf_block}"
        )
        redraw_flow_net()

    def on_shape_change(label):
        state['shape'] = label
        clear_pin()
        update_state()

    rad_shape.on_clicked(on_shape_change)
    sld_aoa.on_changed(lambda v: (state.__setitem__('aoa', float(v)), update_state()))
    sld_vel.on_changed(lambda v: (state.__setitem__('u_inf', float(v)), update_state()))
    sld_alt.on_changed(lambda v: (state.__setitem__('alt_m', float(v)), update_state()))

    def on_check(label):
        if label == 'Streamlines (ψ)':
            state['show_psi'] = not state['show_psi']
        elif label == 'Equipotential (φ)':
            state['show_phi'] = not state['show_phi']
        elif label == 'Stagnation Pt':
            state['show_stag'] = not state['show_stag']
        update_state()

    chk.on_clicked(on_check)

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        if event.button == 3:
            clear_pin()
            return
        if event.button == 1:
            clear_pin()
            xv, yv = event.xdata, event.ydata
            active_pin['pt'] = (xv, yv)
            active_pin['dot'], = ax.plot(
                xv, yv, 'o', color='#fb923c', markeredgecolor='#0b0e14', markersize=6.8, zorder=13
            )
            active_pin['txt'] = ax.text(
                xv + 0.04, yv + 0.04, 'P', color='#fde68a',
                fontsize=9.0, fontweight='bold', zorder=14
            )
            line = format_point_readout(xv, yv, prefix='P ')
            probe_text.set_text(line)
            print(line)

    def on_mouse_move(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        if active_pin['pt'] is None:
            probe_text.set_text(format_point_readout(event.xdata, event.ydata))

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
    update_state()

    def animate(_frame):
        nonlocal px, py, hist_x, hist_y
        dt_vis = 0.032
        dt_phys = dt_vis / max(state['u_inf'], 1e-3)
        state['t'] += dt_vis

        u1, v1, in1 = eval_flow_fields(
            px, py, state['shape'], state['aoa'], state['u_inf'], state['t'],
            c, mu, R, beta, z_pivot, R_cyl
        )
        u2, v2, in2 = eval_flow_fields(
            px + 0.5 * u1 * dt_phys, py + 0.5 * v1 * dt_phys,
            state['shape'], state['aoa'], state['u_inf'], state['t'] + 0.5 * dt_vis,
            c, mu, R, beta, z_pivot, R_cyl
        )

        px = px + u2 * dt_phys
        py = py + v2 * dt_phys

        reset = (px > x_max + 0.05) | (px < x_min - 0.1) | (np.abs(py) > y_max + 0.05) | in1 | in2
        if np.any(reset):
            n_r = np.sum(reset)
            px[reset] = x_min + rng.uniform(-0.08, 0.08, n_r)
            py[reset] = rng.uniform(y_min * 0.95, y_max * 0.95, n_r)
            hist_x[reset, :] = px[reset, None]
            hist_y[reset, :] = py[reset, None]

        hist_x[:, :-1] = hist_x[:, 1:]
        hist_y[:, :-1] = hist_y[:, 1:]
        hist_x[:, -1] = px
        hist_y[:, -1] = py

        lc.set_segments(np.stack([hist_x, hist_y], axis=2))
        heads.set_data(px, py)
        return lc, heads, body_patch, stag_dot

    anim = FuncAnimation(fig, animate, interval=26, blit=False, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
