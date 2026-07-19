"""
Dipole Lab - nucleo fisico.

Campos exatos de dipolo de Hertz (Jackson, Classical Electrodynamics, eq. 9.18),
validos em TODAS as zonas (proxima, intermediaria e de radiacao), com retardacao.

Convencao de fasores: F(t) = Re[ F~ e^{-i omega t} ]. Medias temporais:
  <u>    = eps0/4 |E|^2 + 1/(4 mu0) |B|^2
  <S>    = 1/(2 mu0) Re(E x B*)
  <T_ij> = 1/2 Re[ eps0 E_i E_j* + B_i B_j*/mu0 ] - delta_ij <u>   (fluxo de momento)

Ponto epistemologico central (impresso tambem na UI): as equacoes de Maxwell
sao LINEARES - os campos somam exatamente. O que nao soma linearmente e a
energia, que e quadratica: |E1+E2|^2 != |E1|^2 + |E2|^2. Os termos cruzados
sao o "efeito coletivo" real (coerencia -> hotspots ~N^2). Este simulador
QUANTIFICA esses termos e os traduz em T_munu e estimativas de campo fraco;
ele nao pode, por construcao, revelar fisica fora das equacoes que resolve.

Aproximacoes declaradas:
  - Dipolos pontuais com momento p0 fixo (fontes ideais, sem back-reaction).
  - "Respiracao" (aproximacao/afastamento periodico) tratada quase-estaticamente:
    valida quando a velocidade dos dipolos << c (f_resp << f_oscilacao).
  - Energia de campo proximo diverge como 1/r^6 num dipolo pontual; a integral
    de energia usa corte r_cut = lambda/8 ao redor de cada dipolo (declarado).
"""
import numpy as np

EPS0 = 8.8541878128e-12   # F/m
MU0 = 4e-7 * np.pi        # H/m
C = 299792458.0           # m/s
G = 6.67430e-11           # m^3 kg^-1 s^-2


# ---------------------------------------------------------------- geometria

def build_array(geometry, n, spacing):
    """Posicoes (N,3) dos dipolos, centradas na origem, momento ao longo de z.

    linha: ao longo de x. anel: no plano xy, raio tal que a corda entre
    vizinhos = spacing. grade: quadrado ~sqrt(N) x sqrt(N) no plano xy.
    """
    if n == 1:
        return np.zeros((1, 3))
    if geometry == "anel":
        raio = spacing / (2.0 * np.sin(np.pi / n))
        ang = 2 * np.pi * np.arange(n) / n
        return np.column_stack([raio * np.cos(ang), raio * np.sin(ang), np.zeros(n)])
    if geometry == "grade":
        lado = int(np.ceil(np.sqrt(n)))
        xs, ys = np.meshgrid(np.arange(lado), np.arange(lado))
        pts = np.column_stack([xs.ravel(), ys.ravel()])[:n].astype(float)
        pts -= pts.mean(axis=0)
        return np.column_stack([pts * spacing, np.zeros(n)])
    # linha
    xs = (np.arange(n) - (n - 1) / 2.0) * spacing
    return np.column_stack([xs, np.zeros(n), np.zeros(n)])


def build_phases(mode, n, dphi=0.0):
    """uniforme: todos em fase. alternada: 0, pi, 0, pi... progressiva: j*dphi."""
    if mode == "alternada":
        return np.pi * (np.arange(n) % 2).astype(float)
    if mode == "progressiva":
        return dphi * np.arange(n, dtype=float)
    return np.zeros(n)


def order_parameter(phases):
    """Parametro de ordem de Kuramoto: r e^{i psi} = (1/N) sum e^{i phi_j}.

    Estado coletivo de fases numa "esfera" classica (analogo geometrico da
    esfera de Bloch para o equador; NAO e um qubit). Previsao falsificavel:
    no limite compacto (d << lambda), P_radiada = N^2 r^2 P_Larmor.
    """
    z = np.mean(np.exp(1j * np.asarray(phases)))
    return float(np.abs(z)), float(np.angle(z))


# ---------------------------------------------------------------- campos

def hertz_fields(points, dip_pos, phases, p0, omega):
    """Fasores E (M,3) e B (M,3) somados sobre os dipolos (soma COERENTE),
    e u_inc (M): soma das densidades de energia individuais (soma INCOERENTE).

    points: (M,3). dip_pos: (Nd,3). phases: (Nd,). Momento p0 z^ em cada dipolo.
    """
    k = omega / C
    m = points.shape[0]
    e_tot = np.zeros((m, 3), dtype=complex)
    b_tot = np.zeros((m, 3), dtype=complex)
    u_inc = np.zeros(m)
    pref_e = p0 / (4 * np.pi * EPS0)
    pref_b = MU0 * C * k * k * p0 / (4 * np.pi)
    for j in range(dip_pos.shape[0]):
        d = points - dip_pos[j]
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        r = np.maximum(r, 1e-12)
        n = d / r[:, None]
        nz = n[:, 2]
        ph = np.exp(1j * (k * r + phases[j]))
        rad = k * k * ph / r                       # termo de radiacao ~1/r
        near = (1.0 / r**3 - 1j * k / r**2) * ph   # zonas proxima/intermediaria
        ej = np.empty((m, 3), dtype=complex)
        # E = pref_e [ rad (z^ - n nz) + near (3 n nz - z^) ]
        ej[:, 0] = pref_e * (-rad * n[:, 0] * nz + near * 3 * n[:, 0] * nz)
        ej[:, 1] = pref_e * (-rad * n[:, 1] * nz + near * 3 * n[:, 1] * nz)
        ej[:, 2] = pref_e * (rad * (1 - nz * nz) + near * (3 * nz * nz - 1))
        # B = pref_b (n x z^) e^{ikr}/r (1 + i/(kr));  n x z^ = (ny, -nx, 0)
        bcom = pref_b * ph / r * (1 + 1j / (k * r))
        bj = np.zeros((m, 3), dtype=complex)
        bj[:, 0] = bcom * n[:, 1]
        bj[:, 1] = -bcom * n[:, 0]
        e_tot += ej
        b_tot += bj
        u_inc += (EPS0 / 4) * np.einsum("ij,ij->i", np.abs(ej), np.abs(ej)) \
            + (1 / (4 * MU0)) * np.einsum("ij,ij->i", np.abs(bj), np.abs(bj))
    return e_tot, b_tot, u_inc


def energy_density(e, b):
    return (EPS0 / 4) * np.einsum("ij,ij->i", np.abs(e), np.abs(e)) \
        + (1 / (4 * MU0)) * np.einsum("ij,ij->i", np.abs(b), np.abs(b))


def poynting(e, b):
    return 0.5 / MU0 * np.real(np.cross(e, np.conj(b)))


def stress_tensor_at(e, b):
    """<T^ij> (3x3, fluxo de momento) num unico ponto: e,b shape (3,) complexos."""
    u = (EPS0 / 4) * np.sum(np.abs(e)**2) + (1 / (4 * MU0)) * np.sum(np.abs(b)**2)
    t = 0.5 * np.real(EPS0 * np.outer(e, np.conj(e)) + np.outer(b, np.conj(b)) / MU0)
    return t - np.eye(3) * u, u


# ---------------------------------------------------------------- integrais

def radiated_power(dip_pos, phases, p0, omega, n_theta=48, n_phi=96):
    """Potencia total radiada: integral de <S>.n^ numa esfera distante."""
    extent = float(np.max(np.linalg.norm(dip_pos, axis=1))) if len(dip_pos) else 0.0
    lam = 2 * np.pi * C / omega
    radius = 60 * lam + 3 * extent
    th = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    phg = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    tt, pp = np.meshgrid(th, phg, indexing="ij")
    nhat = np.column_stack([(np.sin(tt) * np.cos(pp)).ravel(),
                            (np.sin(tt) * np.sin(pp)).ravel(),
                            np.cos(tt).ravel()])
    pts = radius * nhat
    e, b, _ = hertz_fields(pts, dip_pos, phases, p0, omega)
    s = poynting(e, b)
    flux = np.einsum("ij,ij->i", s, nhat)
    dth = np.pi / n_theta
    dph = 2 * np.pi / n_phi
    return float(np.sum(flux * np.sin(tt).ravel()) * radius**2 * dth * dph)


def larmor_power(p0, omega):
    """Potencia analitica de um dipolo de Hertz: P = mu0 p0^2 omega^4 / (12 pi c)."""
    return MU0 * p0**2 * omega**4 / (12 * np.pi * C)


def energy_integrals(dip_pos, phases, p0, omega, half_box, ngrid=44):
    """U_coerente e U_incoerente (J) integrados num cubo [-L,L]^3,
    excluindo esferas r < lambda/8 ao redor de cada dipolo (corte declarado)."""
    lam = 2 * np.pi * C / omega
    r_cut = lam / 8
    ax = np.linspace(-half_box, half_box, ngrid)
    dv = (ax[1] - ax[0])**3
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    mask = np.ones(pts.shape[0], dtype=bool)
    for j in range(dip_pos.shape[0]):
        mask &= np.linalg.norm(pts - dip_pos[j], axis=1) > r_cut
    pts = pts[mask]
    e, b, u_inc = hertz_fields(pts, dip_pos, phases, p0, omega)
    u_coh = energy_density(e, b)
    return float(np.sum(u_coh) * dv), float(np.sum(u_inc) * dv), r_cut


# ---------------------------------------------------------------- campo fraco

def weak_field(u_total, extent, breath_amp, f_resp):
    """Estimativas de ordem de grandeza em relatividade geral, campo fraco.

    massa equivalente     m = U/c^2
    perturbacao estatica  h ~ 2 G m / (c^2 R), R = 1 m
    radiacao quadrupolar  P_gw ~ (G/5c^5) (Q''')^2, Q ~ m d^2 variando na
                          frequencia de respiracao: Q''' ~ a m d^2 (2 pi f_resp)^3
    """
    m_eq = u_total / C**2
    h_1m = 2 * G * m_eq / (C**2 * 1.0)
    d = max(extent, 1e-6)
    qddd = breath_amp * m_eq * d**2 * (2 * np.pi * f_resp)**3
    p_gw = G / (5 * C**5) * qddd**2
    return m_eq, h_1m, p_gw


# ---------------------------------------------------------------- validacao

if __name__ == "__main__":
    # Fase 1 da metodologia: validar o dipolo unico contra a formula analitica.
    f = 1e9
    omega = 2 * np.pi * f
    p0 = 1e-12
    p_num = radiated_power(np.zeros((1, 3)), np.zeros(1), p0, omega)
    p_ana = larmor_power(p0, omega)
    err = abs(p_num - p_ana) / p_ana * 100
    print(f"[1 dipolo] P numerica = {p_num:.6e} W | Larmor = {p_ana:.6e} W | erro = {err:.4f}%")

    # Limites conhecidos de 2 dipolos em fase:
    lam = C / f
    for d_lam, esperado in [(0.01, "~4x P1 (coerente, d->0)"), (10.0, "~2x P1 (incoerente, d>>lambda)")]:
        pos = build_array("linha", 2, d_lam * lam)
        p2 = radiated_power(pos, np.zeros(2), p0, omega)
        print(f"[2 dipolos, d={d_lam}lam] P/P1 = {p2/p_ana:.4f}  esperado {esperado}")

    # Anti-fase colada: cancelamento (P -> 0)
    pos = build_array("linha", 2, 0.01 * lam)
    p2 = radiated_power(pos, np.array([0.0, np.pi]), p0, omega)
    print(f"[2 dipolos anti-fase, d=0.01lam] P/P1 = {p2/p_ana:.6f}  esperado ~0 (cancelamento)")
