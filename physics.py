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

def hertz_fields(points, dip_pos, phases, p0, omega, pdir=None):
    """Fasores E (M,3) e B (M,3) somados sobre os dipolos (soma COERENTE),
    e u_inc (M): soma das densidades de energia individuais (soma INCOERENTE).

    points: (M,3). dip_pos: (Nd,3). phases: (Nd,). Momento de modulo p0.
    pdir: (Nd,3) direcoes unitarias do momento, ou None para z^ em todos
    (comportamento historico; um arranjo inclinado de verdade gira o momento
    junto com a posicao, entao inclinacao exige passar pdir).
    """
    k = omega / C
    m = points.shape[0]
    nd = dip_pos.shape[0]
    if pdir is None:
        u_dir = np.zeros((nd, 3))
        u_dir[:, 2] = 1.0
    else:
        u_dir = np.asarray(pdir, dtype=float)
        u_dir = u_dir / np.linalg.norm(u_dir, axis=1)[:, None]
    e_tot = np.zeros((m, 3), dtype=complex)
    b_tot = np.zeros((m, 3), dtype=complex)
    u_inc = np.zeros(m)
    pref_e = p0 / (4 * np.pi * EPS0)
    pref_b = MU0 * C * k * k * p0 / (4 * np.pi)
    for j in range(nd):
        d = points - dip_pos[j]
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        r = np.maximum(r, 1e-12)
        n = d / r[:, None]
        uj = u_dir[j]
        npu = n @ uj                               # n.p^ (era nz quando p^=z^)
        ph = np.exp(1j * (k * r + phases[j]))
        rad = k * k * ph / r                       # termo de radiacao ~1/r
        near = (1.0 / r**3 - 1j * k / r**2) * ph   # zonas proxima/intermediaria
        # E = pref_e [ rad (p^ - n (n.p^)) + near (3 n (n.p^) - p^) ]
        ej = pref_e * (rad[:, None] * (uj[None, :] - n * npu[:, None])
                       + near[:, None] * (3 * n * npu[:, None] - uj[None, :]))
        # B = pref_b (n x p^) e^{ikr}/r (1 + i/(kr))
        bcom = pref_b * ph / r * (1 + 1j / (k * r))
        bj = bcom[:, None] * np.cross(n, uj[None, :])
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

def _sphere_grid(radius, n_theta, n_phi):
    """Malha de quadratura (ponto-medio) sobre uma esfera de raio dado.

    Devolve (pts, nhat, w) com w = sin(theta) dtheta dphi R^2, de modo que
    a integral de superficie de f vira simplesmente sum(f * w).
    """
    th = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    phg = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    tt, pp = np.meshgrid(th, phg, indexing="ij")
    nhat = np.column_stack([(np.sin(tt) * np.cos(pp)).ravel(),
                            (np.sin(tt) * np.sin(pp)).ravel(),
                            np.cos(tt).ravel()])
    w = np.sin(tt).ravel() * (np.pi / n_theta) * (2 * np.pi / n_phi) * radius**2
    return radius * nhat, nhat, w


def _far_radius(dip_pos, omega):
    """Raio de uma esfera confortavelmente na zona de radiacao do arranjo."""
    extent = float(np.max(np.linalg.norm(dip_pos, axis=1))) if len(dip_pos) else 0.0
    return 60 * (2 * np.pi * C / omega) + 3 * extent


def radiated_power(dip_pos, phases, p0, omega, n_theta=48, n_phi=96, pdir=None):
    """Potencia total radiada: integral de <S>.n^ numa esfera distante."""
    pts, nhat, w = _sphere_grid(_far_radius(dip_pos, omega), n_theta, n_phi)
    e, b, _ = hertz_fields(pts, dip_pos, phases, p0, omega, pdir)
    return float(np.sum(np.einsum("ij,ij->i", poynting(e, b), nhat) * w))


def net_force(dip_pos, phases, p0, omega, n_theta=64, n_phi=128, radius=None,
              pdir=None):
    """Forca liquida media sobre TUDO que estiver dentro da esfera.

    Conservacao de momento em eletrodinamica (Jackson, cap. 6): a forca sobre
    as fontes contidas num volume V e

        F_i = integral_S <T_ij> n_j dA  -  d/dt integral_V g_i dV

    e em regime periodico o segundo termo tem media temporal NULA. Portanto a
    forca liquida media E o fluxo de momento que atravessa a superficie, e nada
    mais. "Empuxo sem expulsar momento" nao e hipotese a testar em bancada: e
    uma extrapolacao pra fora do dominio de validade da intuicao, e as mesmas
    equacoes de Maxwell que este modulo ja resolve dizem que a integral fecha
    em zero. Esta funcao existe pra que isso seja MEDIDO aqui, com barra de
    erro, em vez de postulado dos dois lados da discussao.

    Devolve (F, F_recuo, P_rad):
      F       (3,) pelo tensor de tensoes; vale em qualquer raio
      F_recuo (3,) por -(1/c) integral (S.n^) n^ dA; so vale na zona de radiacao
      P_rad   escalar, pra ler |F| na sua escala natural, P/c
    Na zona de radiacao os dois coincidem: a diferenca entre eles mede quanto
    campo proximo ainda cruza a esfera, ou seja, se o raio foi longe o bastante.
    """
    if radius is None:
        radius = _far_radius(dip_pos, omega)
    pts, nhat, w = _sphere_grid(radius, n_theta, n_phi)
    e, b, _ = hertz_fields(pts, dip_pos, phases, p0, omega, pdir)
    # T.n^ = 1/2 Re[eps0 E (E*.n^) + B (B*.n^)/mu0] - u n^
    en = np.einsum("ij,ij->i", np.conj(e), nhat)
    bn = np.einsum("ij,ij->i", np.conj(b), nhat)
    tn = 0.5 * np.real(EPS0 * e * en[:, None] + b * bn[:, None] / MU0)
    tn -= energy_density(e, b)[:, None] * nhat
    flux = np.einsum("ij,ij->i", poynting(e, b), nhat)
    return (np.einsum("ij,i->j", tn, w),
            -np.einsum("i,ij,i->j", flux, nhat, w) / C,
            float(np.sum(flux * w)))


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

    # ---- Fase 2: forca liquida. Escala natural de comparacao: P/c (recuo de
    # um feixe perfeitamente colimado). |F|/(P/c) e a fracao de direcionalidade:
    # 0 = arranjo que nao empurra nada, 1 = teto do foguete de foton.
    print("\n--- forca liquida: <F> = integral <T>.n^ dA, em unidades de P/c ---")
    casos = [
        ("1 dipolo",                  build_array("linha", 1, 0.0),        np.zeros(1)),
        ("anel N=8, fase uniforme",   build_array("anel", 8, 0.5 * lam),   build_phases("uniforme", 8)),
        ("anel N=8, fase alternada",  build_array("anel", 8, 0.5 * lam),   build_phases("alternada", 8)),
        ("linha N=8, uniforme",       build_array("linha", 8, 0.5 * lam),  build_phases("uniforme", 8)),
        ("linha N=8, progressiva",    build_array("linha", 8, 0.5 * lam),  build_phases("progressiva", 8, np.pi / 2)),
        ("linha N=8, progressiva 3pi/4", build_array("linha", 8, 0.5 * lam), build_phases("progressiva", 8, 3 * np.pi / 4)),
    ]
    for nome, pos, ph_ in casos:
        f, f_rec, prad = net_force(pos, ph_, p0, omega)
        escala = prad / C
        frac = np.linalg.norm(f) / escala if escala > 0 else 0.0
        # discordancia entre as duas contas = campo proximo residual na esfera
        disc = np.linalg.norm(f - f_rec) / escala if escala > 0 else 0.0
        print(f"[{nome:28s}] |F|/(P/c) = {frac:8.5f}   F/(P/c) = "
              f"({f[0]/escala:+.5f}, {f[1]/escala:+.5f}, {f[2]/escala:+.5f})"
              f"   |F-F_recuo|/(P/c) = {disc:.2e}")

    # ---- Dois aneis coaxiais com a fase circulando: o que este lab consegue
    # modelar da ideia "dois toros contra-rotativos". Fase progressiva ao redor
    # de um anel e um modo azimutal m = +-1 (o padrao circula).
    #
    # O resultado nao e "as forcas se cancelam". E uma REGRA DE SELECAO:
    #   - cada anel e planar, e arranjo planar de dipolos identicos radia
    #     simetricamente em relacao ao proprio plano -> momento axial zero;
    #   - o termo de interferencia entre m=+1 e m=-1 carrega dependencia
    #     azimutal e^{2i phi}, e momento no eixo exige indice azimutal 0.
    #     Logo o cruzado integra a zero em phi -- para QUALQUER defasagem
    #     entre os aneis. Contra-rotacao e exatamente a configuracao que nao
    #     consegue produzir empuxo axial.
    # Co-rotativos (m igual) com defasagem axial ja tem cruzado com indice 0:
    # ai aparece forca -- e ela e recuo de feixe endfire comum, nada mais.
    def dois_aneis(dphi_a, dphi_b, sep, offset=0.0, n=8, spac=0.5):
        a = build_array("anel", n, spac * lam) + np.array([0, 0, +sep * lam / 2])
        b = build_array("anel", n, spac * lam) + np.array([0, 0, -sep * lam / 2])
        return (np.vstack([a, b]),
                np.concatenate([build_phases("progressiva", n, dphi_a),
                                build_phases("progressiva", n, dphi_b) + offset]))
    print("\n--- dois aneis coaxiais, fase circulando (analogo de toro) ---")
    dphi = 2 * np.pi / 8
    for nome, (pos_, ph2) in [
            ("contra-rotativos, sem defasagem", dois_aneis(+dphi, -dphi, 0.5)),
            ("contra-rotativos, defasados 0.3pi", dois_aneis(+dphi, -dphi, 0.5, 0.3 * np.pi)),
            ("contra-rotativos, defasados 0.5pi", dois_aneis(+dphi, -dphi, 0.5, 0.5 * np.pi)),
            ("co-rotativos, sem defasagem",     dois_aneis(+dphi, +dphi, 0.5)),
            ("co-rotativos, defasados 0.3pi",   dois_aneis(+dphi, +dphi, 0.5, 0.3 * np.pi)),
            ("co-rotativos, defasados 0.5pi",   dois_aneis(+dphi, +dphi, 0.5, 0.5 * np.pi)),
    ]:
        f, f_rec, prad = net_force(pos_, ph2, p0, omega)
        esc = prad / C
        print(f"[{nome:34s}] F_z/(P/c) = {f[2]/esc:+.6f}   |F|/(P/c) = "
              f"{np.linalg.norm(f)/esc:.6f}   |F| = {np.linalg.norm(f):.3e} N")

    # ---- Quebra de simetria: a regra de selecao acima vale para aneis
    # COAXIAIS, paralelos e de raio igual. Inclinar ou deslocar um deles quebra
    # a simetria e a forca aparece -- sempre como recuo, sempre abaixo de P/c,
    # e (o ponto interessante) uma ordem de grandeza PIOR que simplesmente
    # defasar uma linha. O momento do dipolo gira junto com a posicao (pdir).
    def _rotx(beta):
        c, s = np.cos(beta), np.sin(beta)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def aneis_quebrados(beta=0.0, desloc=0.0, offset=0.0, sep=0.5, spac=0.5, nn=8):
        base = build_array("anel", nn, spac * lam)
        rot = _rotx(beta)
        pos_ = np.vstack([base + np.array([0, 0, +sep * lam / 2]),
                          base @ rot.T + np.array([desloc * lam, 0, -sep * lam / 2])])
        pdir_ = np.vstack([np.tile([0, 0, 1.0], (nn, 1)),
                           np.tile(rot @ np.array([0, 0, 1.0]), (nn, 1))])
        phs_ = np.concatenate([build_phases("progressiva", nn, 2 * np.pi / nn),
                               build_phases("progressiva", nn, -2 * np.pi / nn) + offset])
        return pos_, phs_, pdir_

    print("\n--- contra-rotativos, quebrando a simetria ---")
    for nome, kw in [("coaxial, alinhado (referencia)", {}),
                     ("inclinado 30 graus",             {"beta": np.pi / 6}),
                     ("deslocado 0.5 lam",              {"desloc": 0.5}),
                     ("inclinado 90 + offset 0.3pi",    {"beta": np.pi / 2,
                                                         "offset": 0.3 * np.pi})]:
        pos_, phs_, pdir_ = aneis_quebrados(**kw)
        f, _, prad = net_force(pos_, phs_, p0, omega, n_theta=48, n_phi=96, pdir=pdir_)
        esc = prad / C
        print(f"[{nome:30s}] |F|/(P/c) = {np.linalg.norm(f)/esc:.6f}   "
              f"F/(P/c) = ({f[0]/esc:+.5f}, {f[1]/esc:+.5f}, {f[2]/esc:+.5f})")
    print("  (comparar com linha N=8 progressiva: 0.46629 -- geometria toroidal")
    print("   e uma forma RUIM de direcionar momento, nao so uma forma comum)")

    # Independencia do raio: se F e mesmo fluxo de momento em regime estacionario,
    # nao pode depender de onde a superficie foi desenhada. Inclui um caso de
    # fases aleatorias, onde nenhuma simetria da malha ajuda o resultado.
    rng_v = np.random.default_rng(3)
    pos = build_array("linha", 8, 0.5 * lam)
    ph_ = build_phases("progressiva", 8, np.pi / 2)
    pos_r = build_array("grade", 9, 0.7 * lam)
    ph_r = rng_v.uniform(0, 2 * np.pi, 9)
    print("\n--- mesma configuracao, esferas de raios diferentes ---")
    for mult in (20, 60, 180):
        f, _, prad = net_force(pos, ph_, p0, omega, radius=mult * lam)
        g, g_rec, qrad = net_force(pos_r, ph_r, p0, omega, radius=mult * lam)
        print(f"[R = {mult:3d} lam] linha progressiva F_x/(P/c) = {f[0]/(prad/C):+.6f}"
              f"   |  grade aleatoria |F|/(P/c) = {np.linalg.norm(g)/(qrad/C):.6f}"
              f"  (|F-F_recuo|/(P/c) = {np.linalg.norm(g-g_rec)/(qrad/C):.1e})")
