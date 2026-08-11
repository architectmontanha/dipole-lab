"""
Dipole Lab - servidor local (porta 8744).

Serve a interface estatica e expoe a simulacao:
  POST /api/simulate  -> mapas (slice z=0) + integrais + estimativas de campo fraco
  POST /api/probe     -> tensor T_munu completo num ponto clicado

Uso: python server.py
"""
import json
import numpy as np
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import os

import physics as ph

PORT = 8744
ROOT = os.path.dirname(os.path.abspath(__file__))

GRID = 150      # resolucao do slice 2D
QUIVER = 21     # resolucao do campo de Poynting (setas)


def parse_params(body):
    n = int(body.get("n", 8))
    geometry = body.get("geometry", "linha")
    spacing_lam = float(body.get("spacing_lam", 0.5))
    freq = float(body.get("freq", 1e9))
    phase_mode = body.get("phase_mode", "uniforme")
    dphi = float(body.get("dphi", 0.0))
    p0 = float(body.get("p0", 1e-12))
    breath_amp = float(body.get("breath_amp", 0.0))
    breath_tau = float(body.get("breath_tau", 0.0))
    f_resp = float(body.get("f_resp", 10.0))

    omega = 2 * np.pi * freq
    lam = ph.C / freq
    spacing = spacing_lam * lam
    # respiracao quase-estatica: fator de escala nas posicoes
    scale = 1.0 + breath_amp * np.sin(2 * np.pi * breath_tau)
    pos = ph.build_array(geometry, n, spacing) * scale
    phases = ph.build_phases(phase_mode, n, dphi)
    extent = 2 * float(np.max(np.linalg.norm(pos, axis=1))) if n > 1 else 0.0
    return dict(n=n, pos=pos, phases=phases, p0=p0, omega=omega, lam=lam,
                extent=extent, breath_amp=breath_amp, f_resp=f_resp)


def view_half(p):
    """Meia-largura da janela de visualizacao (m)."""
    return max(2.2 * p["lam"], 0.72 * p["extent"] + 1.2 * p["lam"])


def simulate(body):
    p = parse_params(body)
    half = view_half(p)

    # ---- slice z=0: energia coerente vs incoerente
    ax = np.linspace(-half, half, GRID)
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    e, b, u_inc = ph.hertz_fields(pts, p["pos"], p["phases"], p["p0"], p["omega"])
    u_coh = ph.energy_density(e, b)
    ratio = u_coh / np.maximum(u_inc, 1e-300)

    # ---- Poynting em grade grossa (setas)
    axq = np.linspace(-half, half, QUIVER)
    qx, qy = np.meshgrid(axq, axq, indexing="xy")
    ptsq = np.column_stack([qx.ravel(), qy.ravel(), np.zeros(qx.size)])
    eq, bq, _ = ph.hertz_fields(ptsq, p["pos"], p["phases"], p["p0"], p["omega"])
    s = ph.poynting(eq, bq)

    # ---- integrais e potencias
    box = 0.6 * p["extent"] + 1.6 * p["lam"]
    u_tot_coh, u_tot_inc, r_cut = ph.energy_integrals(
        p["pos"], p["phases"], p["p0"], p["omega"], box)
    p_rad = ph.radiated_power(p["pos"], p["phases"], p["p0"], p["omega"])
    p1 = ph.larmor_power(p["p0"], p["omega"])

    # ---- forca liquida: fluxo de momento pela esfera distante. |F| <= P/c,
    # com igualdade so pra feixe perfeitamente colimado; a fracao e a
    # direcionalidade de momento do arranjo.
    f_net, f_rec, _ = ph.net_force(p["pos"], p["phases"], p["p0"], p["omega"],
                                   n_theta=48, n_phi=96)
    f_mag = float(np.linalg.norm(f_net))
    f_teto = p_rad / ph.C

    # ---- relatividade geral, campo fraco
    m_eq, h_1m, p_gw = ph.weak_field(u_tot_coh, max(p["extent"], p["lam"]),
                                     p["breath_amp"], p["f_resp"])

    log_coh = np.log10(np.maximum(u_coh, 1e-300))
    log_inc = np.log10(np.maximum(u_inc, 1e-300))
    return {
        "grid": GRID, "half": half, "lam": p["lam"],
        "u_coh_log": np.round(log_coh, 3).reshape(GRID, GRID).tolist(),
        "u_inc_log": np.round(log_inc, 3).reshape(GRID, GRID).tolist(),
        "ratio": np.round(np.minimum(ratio, 1e6), 4).reshape(GRID, GRID).tolist(),
        "quiver": {"n": QUIVER,
                   "sx": np.round(s[:, 0], 12).reshape(QUIVER, QUIVER).tolist(),
                   "sy": np.round(s[:, 1], 12).reshape(QUIVER, QUIVER).tolist()},
        "dipoles": (p["pos"] / p["lam"]).tolist(),
        "scalars": {
            "n": p["n"],
            "U_coh": u_tot_coh, "U_inc": u_tot_inc,
            "U_ratio": u_tot_coh / u_tot_inc if u_tot_inc > 0 else 0.0,
            "r_cut": r_cut, "box": box,
            "P_rad": p_rad, "P1": p1,
            "P_gain": p_rad / (p["n"] * p1) if p1 > 0 else 0.0,
            "peak_ratio": float(np.max(ratio)),
            "F": f_net.tolist(), "F_mag": f_mag,
            "F_teto": f_teto,
            "F_frac": f_mag / f_teto if f_teto > 0 else 0.0,
            "F_resid": float(np.linalg.norm(f_net - f_rec)) / f_teto if f_teto > 0 else 0.0,
            "m_eq": m_eq, "h_1m": h_1m, "P_gw": p_gw,
            "h_vs_ligo": h_1m / 1e-21,
        },
    }


def sweep(body):
    """Teste da previsao de coerencia: P/(N^2 P1) vs r^2 (parametro de ordem).

    Varre configuracoes de fase — estruturadas (uniforme, alternada,
    progressivas) e aleatorias com concentracao variavel (von Mises) — na
    geometria atual, e devolve os pares (r^2, P/(N^2 P1)). No limite
    d << lambda a teoria preve os pontos na reta identidade.
    """
    p = parse_params(body)
    n = p["n"]
    rng = np.random.default_rng(int(body.get("seed", 7)))
    configs = [np.zeros(n), ph.build_phases("alternada", n)]
    for dphi in np.linspace(0.0, 2 * np.pi, 12, endpoint=False):
        configs.append(ph.build_phases("progressiva", n, dphi))
    for kappa in (0.0, 0.3, 1.0, 2.0, 4.0, 8.0, 20.0):
        for _ in range(5):
            configs.append(rng.vonmises(0.0, max(kappa, 1e-9), n))
    p1 = ph.larmor_power(p["p0"], p["omega"])
    pts = []
    for phases in configs:
        r, _ = ph.order_parameter(phases)
        prad = ph.radiated_power(p["pos"], phases, p["p0"], p["omega"],
                                 n_theta=24, n_phi=48)
        pts.append([round(r * r, 5), round(prad / (n * n * p1), 5)])
    return {"points": pts, "n": n}


def probe(body):
    """Tensor T^munu completo (SI) num ponto (x, y, 0) do slice."""
    p = parse_params(body)
    pt = np.array([[float(body["x"]), float(body["y"]), 0.0]])
    e, b, _ = ph.hertz_fields(pt, p["pos"], p["phases"], p["p0"], p["omega"])
    s = ph.poynting(e, b)[0]
    t3, u = ph.stress_tensor_at(e[0], b[0])
    # T^{0mu} = (u, S/c); T^{i0} = S_i/c; T^{ij} = fluxo de momento
    t = np.zeros((4, 4))
    t[0, 0] = u
    t[0, 1:] = s / ph.C
    t[1:, 0] = s / ph.C
    t[1:, 1:] = t3
    return {"T": t.tolist(), "u": float(u), "S": s.tolist()}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/simulate":
                out = simulate(body)
            elif self.path == "/api/probe":
                out = probe(body)
            elif self.path == "/api/sweep":
                out = sweep(body)
            else:
                self.send_error(404)
                return
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:  # noqa: BLE001 - erro vira JSON pro front
            data = json.dumps({"error": str(exc)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    print(f"Dipole Lab em http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
