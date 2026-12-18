# -*- coding: utf-8 -*-
"""
MODULE GRAPHIQUE : ÉVOLUTION TEMPORELLE DES OBSTACLES (RAPPROCHEMENT / ÉLOIGNEMENT)
==================================================================================
À partir des objets suivis par analysis_3d.py : distance (Z) et écart latéral (X) de chaque objet
en fonction du temps vidéo, et bilan « se rapproche / s'éloigne ».
- generer_bloc_html_evolution_objets() : onglet 4 du rapport report_3d.py ;
- generer_graphe_evolution_objets()    : output/evolution_objets_3d.html et bilan_rapprochement_objets.csv.
Ignore automatiquement les objets détectés sur une seule image.
"""

import json
import os
import pandas as pd

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

PALETTE_CATEGORIES = [
    "#38bdf8",  # Bleu ciel
    "#f59e0b",  # Ambre
    "#a855f7",  # Violet
    "#22c55e",  # Vert
    "#ec4899",  # Rose
    "#14b8a6",  # Turquoise
    "#f97316",  # Orange
    "#818cf8",  # Indigo
]


def _construire_series_et_bilan(resultat):
    """Construit les séries par objet (>= 2 frames), la liste des catégories et le bilan."""
    traj = resultat.get("trajectoires_objets", [])
    if not traj:
        return [], [], pd.DataFrame()

    df = pd.DataFrame(traj).copy()
    if "obj_id" not in df.columns or "Z_3d_m" not in df.columns:
        return [], [], pd.DataFrame()

    if "sec_video" not in df.columns:
        df["sec_video"] = df.index
    if "X_3d_m" not in df.columns:
        df["X_3d_m"] = 0.0
    if "categorie" not in df.columns:
        df["categorie"] = df["label"] if "label" in df.columns else "Autre"
    if "label" not in df.columns:
        df["label"] = df["categorie"]

    df["categorie"] = df["categorie"].fillna("Autre").astype(str).str.strip()
    df["label"] = df["label"].fillna(df["categorie"]).astype(str).str.strip()

    categories_detectees = []
    series_liste = []
    bilan_mouvement = []

    for obj_id, grp in df.groupby("obj_id"):
        grp = grp.sort_values("sec_video")
        if len(grp) < 2:
            continue

        cat = str(grp["categorie"].iloc[0])
        if cat not in categories_detectees:
            categories_detectees.append(cat)

        secs = [int(v) if float(v).is_integer() else round(float(v), 2) for v in grp["sec_video"]]
        z_vals = [round(float(v), 2) for v in grp["Z_3d_m"]]
        x_vals = [round(float(v), 2) for v in grp["X_3d_m"]]
        abs_x_vals = [round(abs(float(v)), 2) for v in grp["X_3d_m"]]

        delta_z = float(grp["Z_3d_m"].iloc[-1] - grp["Z_3d_m"].iloc[0])
        delta_x_abs = float(grp["X_3d_m"].abs().iloc[-1] - grp["X_3d_m"].abs().iloc[0])
        dt = max(1.0, float(grp["sec_video"].iloc[-1] - grp["sec_video"].iloc[0]))
        v_rapprochement_ms = -delta_z / dt

        if delta_z < -1.5:
            tendance = f"Se rapproche ({v_rapprochement_ms * 3.6:.1f} km/h rel.)"
        elif delta_z > 1.5:
            tendance = f"S'éloigne ({abs(v_rapprochement_ms) * 3.6:.1f} km/h rel.)"
        else:
            tendance = "Distance quasi-constante"

        if delta_x_abs < -0.3:
            tendance += " + Converge vers les rails"
        elif delta_x_abs > 0.3:
            tendance += " + S'écarte des rails"

        intrusion = any(ax <= 1.5 for ax in abs_x_vals)

        series_liste.append({
            "obj_id": str(obj_id),
            "titre": f"ID:{obj_id} ({cat})",
            "categorie": cat,
            "label": str(grp["label"].iloc[0]),
            "nb_frames": int(len(grp)),
            "sec": secs,
            "z": z_vals,
            "x": x_vals,
            "abs_x": abs_x_vals,
            "z_min": round(min(z_vals), 2),
            "z_max": round(max(z_vals), 2),
            "x_min_abs": round(min(abs_x_vals), 2),
            "intrusion": bool(intrusion),
            "dynamique": tendance,
        })

        bilan_mouvement.append({
            "obj_id": f"ID:{obj_id}",
            "categorie": cat,
            "label": str(grp["label"].iloc[0]),
            "nb_frames": int(len(grp)),
            "sec_debut": secs[0],
            "sec_fin": secs[-1],
            "Z_debut_m": z_vals[0],
            "Z_fin_m": z_vals[-1],
            "X_debut_m": x_vals[0],
            "X_fin_m": x_vals[-1],
            "dynamique": tendance,
        })

    couleurs_cat = {
        cat: PALETTE_CATEGORIES[i % len(PALETTE_CATEGORIES)]
        for i, cat in enumerate(categories_detectees)
    }
    for s in series_liste:
        s["couleur"] = couleurs_cat[s["categorie"]]

    return series_liste, couleurs_cat, pd.DataFrame(bilan_mouvement)


def generer_bloc_html_evolution_objets(resultat, dossier_sortie="output"):
    """Retourne le fragment HTML interactif (sans légende droite, cases par catégorie, clic sur chemin, listing repliable)."""
    series_liste, couleurs_cat, df_bilan = _construire_series_et_bilan(resultat)
    if not series_liste:
        return (
            "<div class='card'><h2>Évolution spatio-temporelle des objets suivis</h2>"
            "<p style='color:#9fadb1;'>Aucun objet suivi sur au moins 2 frames pour cette séquence vidéo.</p></div>"
        )

    os.makedirs(dossier_sortie, exist_ok=True)
    chemin_csv = os.path.join(dossier_sortie, "bilan_rapprochement_objets.csv")
    df_bilan.to_csv(chemin_csv, index=False, encoding="utf-8-sig")

    badges_html = "".join(
        f'<span><i class="dot" style="background:{col};"></i>{cat}</span>'
        for cat, col in couleurs_cat.items()
    )

    checkboxes_html = "".join(
        f'<label style="cursor:pointer; display:inline-flex; align-items:center; gap:5px;">'
        f'<input type="checkbox" class="chk-cat-evo" data-cat="{cat}" checked onchange="rendreGraphiqueEvolution()">'
        f'<i class="dot" style="background:{col}; margin-right:0;"></i>{cat}'
        f'</label>'
        for cat, col in couleurs_cat.items()
    )

    lignes_bilan = []
    for _, r in df_bilan.iterrows():
        dyn = str(r["dynamique"])
        style_dyn = "color:#ff6b6b;font-weight:600;" if "Se rapproche" in dyn else "color:#cfd8dc;"
        lignes_bilan.append(
            f"<tr>"
            f"<td><b>{r['obj_id']}</b></td>"
            f"<td>{r['categorie']} ({r['label']})</td>"
            f"<td>{r['nb_frames']} frames</td>"
            f"<td>{r['sec_debut']}s → {r['sec_fin']}s</td>"
            f"<td>{r['Z_debut_m']} m → {r['Z_fin_m']} m</td>"
            f"<td>{r['X_debut_m']} m → {r['X_fin_m']} m</td>"
            f"<td style='{style_dyn}'>{dyn}</td>"
            f"</tr>"
        )

    return f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
            <h2 style="margin:0;">Graphiques d'évolution spatio-temporelle (Objets suivis sur ≥ 2 frames)</h2>
            <div style="display:flex; gap:14px; flex-wrap:wrap; font-size:0.8rem; color:#cbd5e1;">
                {badges_html}
            </div>
        </div>

        <div style="background:#070d19; border:1px solid #243552; border-radius:6px; padding:9px 12px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; font-size:0.82rem;">
            <div style="display:flex; gap:14px; flex-wrap:wrap; align-items:center;">
                <strong style="color:#94a3b8;">Catégories détectées :</strong>
                {checkboxes_html}
            </div>
            <div style="display:flex; gap:6px;">
                <button type="button" class="btn" onclick="setToutesCategoriesEvo(true)">Tout cocher</button>
                <button type="button" class="btn" onclick="setToutesCategoriesEvo(false)">Tout décocher</button>
            </div>
        </div>

        <div id="plotly_evolution_3d" style="width:100%; height:640px; background:#131c22; border:1px solid #243552; border-radius:6px;"></div>

        <div id="evo_chemin_info" style="margin-top:12px; background:#070d19; border:1px solid #243552; border-radius:6px; padding:10px 14px; font-size:0.83rem; color:#e2e8f0;">
            Cliquez sur un chemin (courbe/points) dans le graphique ci-dessus pour afficher ses informations détaillées.
        </div>
    </div>

    <details class="card" style="padding:12px 16px;">
        <summary style="cursor:pointer; font-weight:700; color:#38bdf8; font-size:0.92rem;">
            Bilan cinématique par objet suivi ({len(df_bilan)} objets) — Cliquer pour développer
        </summary>
        <div style="margin-top:12px; overflow-x:auto;">
            <table>
                <thead>
                    <tr>
                        <th>ID Objet</th>
                        <th>Catégorie / Label</th>
                        <th>Apparitions</th>
                        <th>Plage temps</th>
                        <th>Distance Z (début → fin)</th>
                        <th>Écart latéral X (début → fin)</th>
                        <th>Dynamique observée</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(lignes_bilan)}
                </tbody>
            </table>
        </div>
    </details>

    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <script>
        (function() {{
            const SERIES_EVO = {json.dumps(series_liste, ensure_ascii=False)};

            window.setToutesCategoriesEvo = function(etat) {{
                document.querySelectorAll('.chk-cat-evo').forEach(chk => {{ chk.checked = Boolean(etat); }});
                window.rendreGraphiqueEvolution();
            }};

            window.afficherInfoCheminEvo = function(s) {{
                const box = document.getElementById('evo_chemin_info');
                if (!box || !s) return;
                const gabTxt = s.intrusion
                    ? '<span style="color:#ef4444;font-weight:700;">OUI (≤ 1.5 m)</span>'
                    : '<span style="color:#22c55e;font-weight:700;">Non</span>';
                box.innerHTML = `
                    <div><i class="dot" style="background:${{s.couleur}};"></i><strong>${{s.titre}}</strong> (${{s.label}}) — <span style="color:#38bdf8;">${{s.dynamique}}</span></div>
                    <div style="margin-top:4px; color:#94a3b8; font-size:0.79rem;">
                        Frames : <strong>${{s.nb_frames}}</strong> | Distance Z : <strong>${{s.z_min}} m → ${{s.z_max}} m</strong> | Écart |X| min : <strong>${{s.x_min_abs}} m</strong> | Intrusion gabarit : ${{gabTxt}}
                    </div>
                `;
            }};

            window.rendreGraphiqueEvolution = function() {{
                const el = document.getElementById('plotly_evolution_3d');
                if (!el || !window.Plotly) return;

                const actives = new Set();
                document.querySelectorAll('.chk-cat-evo').forEach(chk => {{
                    if (chk.checked && chk.dataset.cat) actives.add(chk.dataset.cat);
                }});

                const traces = [];
                SERIES_EVO.forEach(s => {{
                    if (!actives.has(s.categorie)) return;
                    const hover = s.sec.map((sec, idx) =>
                        `${{s.titre}}<br>Seconde: ${{sec}}s<br>Distance Z: ${{s.z[idx]}} m<br>Écart rails |X|: ${{s.abs_x[idx]}} m`
                    );
                    traces.push({{
                        x: s.sec, y: s.z, mode: 'lines+markers',
                        line: {{ color: s.couleur, width: 2 }},
                        marker: {{ color: s.couleur, size: 5 }},
                        text: hover, hoverinfo: 'text',
                        xaxis: 'x', yaxis: 'y', customdata: s.obj_id
                    }});
                    traces.push({{
                        x: s.sec, y: s.abs_x, mode: 'lines+markers',
                        line: {{ color: s.couleur, width: 2 }},
                        marker: {{ color: s.couleur, size: 5 }},
                        text: hover, hoverinfo: 'text',
                        xaxis: 'x', yaxis: 'y2', customdata: s.obj_id
                    }});
                }});

                const layout = {{
                    title: 'Évolution spatio-temporelle des objets suivis (≥ 2 frames)',
                    showlegend: false,
                    template: 'plotly_dark',
                    paper_bgcolor: '#18222a',
                    plot_bgcolor: '#131c22',
                    height: 640,
                    margin: {{ l: 60, r: 24, t: 54, b: 48 }},
                    grid: {{ rows: 2, columns: 1, pattern: 'independent', roworder: 'top to bottom' }},
                    xaxis: {{ title: 'Temps vidéo (secondes)' }},
                    yaxis: {{ title: 'Distance devant le train Z (m)' }},
                    yaxis2: {{ title: "Distance latérale à l'axe |X| (m)" }},
                    shapes: [
                        {{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y2', y0: 1.5, y1: 1.5, line: {{ dash: 'dash', color: 'red', width: 1.5 }} }},
                        {{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y2', y0: 2.5, y1: 2.5, line: {{ dash: 'dot', color: 'orange', width: 1.5 }} }}
                    ],
                    annotations: [
                        {{ text: 'Distance longitudinale devant le train Z (m) — Descend = Se rapproche', xref: 'paper', yref: 'paper', x: 0.5, y: 1.03, showarrow: false, font: {{ size: 12 }} }},
                        {{ text: "Écart latéral par rapport à l'axe des rails |X| (m) — Sous la ligne rouge = Intrusion gabarit", xref: 'paper', yref: 'paper', x: 0.5, y: 0.46, showarrow: false, font: {{ size: 12 }} }}
                    ]
                }};

                Plotly.react(el, traces, layout, {{ responsive: true, displaylogo: false }}).then(() => {{
                    if (el.removeAllListeners) el.removeAllListeners('plotly_click');
                    el.on('plotly_click', ev => {{
                        if (!ev || !ev.points || !ev.points.length) return;
                        const idSel = ev.points[0].data && ev.points[0].data.customdata;
                        const found = SERIES_EVO.find(item => item.obj_id === idSel);
                        if (found) window.afficherInfoCheminEvo(found);
                    }});
                }});
            }};

            if (document.readyState === 'loading') {{
                document.addEventListener('DOMContentLoaded', window.rendreGraphiqueEvolution);
            }} else {{
                window.rendreGraphiqueEvolution();
            }}
        }})();
    </script>
    """


def generer_graphe_evolution_objets(resultat, dossier_sortie="output", nom_html="evolution_objets_3d.html"):
    """Conserve l'export autonome HTML + CSV si appelé directement."""
    series_liste, _, df_bilan = _construire_series_et_bilan(resultat)
    if not series_liste or not HAS_PLOTLY:
        print("[INFO] Aucun objet suivi sur >= 2 frames pour générer le graphe d'évolution.")
        return None

    os.makedirs(dossier_sortie, exist_ok=True)
    fig = go.Figure()
    fig.update_layout(showlegend=False, template="plotly_dark", paper_bgcolor="#18222a", plot_bgcolor="#131c22")
    chemin_html = os.path.join(dossier_sortie, nom_html)
    fig.write_html(chemin_html, include_plotlyjs=True)

    chemin_csv = os.path.join(dossier_sortie, "bilan_rapprochement_objets.csv")
    df_bilan.to_csv(chemin_csv, index=False, encoding="utf-8-sig")

    print(f"[SUCCES-3D] Graphe d'évolution généré : {chemin_html}")
    print(f"[SUCCES-3D] Bilan rapprochement/éloignement : {chemin_csv}")
    return chemin_html