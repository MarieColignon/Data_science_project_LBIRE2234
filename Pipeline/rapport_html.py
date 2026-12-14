# -*- coding: utf-8 -*-
"""
MODULE DE GÉNÉRATION DU RAPPORT HTML UNIFIÉ (2 ONGLETS)
=======================================================
  - Onglet 1 : Moniteur Tracé Rectiligne (Canvas interactif + 3 Gabarits)
  - Onglet 2 : Rapport d'Incidents (KPIs + Cartes détaillées des intrusions)
"""

import os
import json


def exporter_dashboard_unifie(resultat, dossier_sortie="output", nom_fichier="rapport_unifie.html"):
    """
    Génère une page HTML unique regroupant le moniteur interactif (onglet 1)
    et le rapport détaillé des incidents (onglet 2).
    """
    os.makedirs(dossier_sortie, exist_ok=True)
    chemin_sortie = os.path.join(dossier_sortie, nom_fichier)

    frames = resultat.get("frames", [])
    uniques = resultat.get("intrusions_uniques", [])
    tableau_gab = resultat.get("tableau_gabarits", [])

    # --- Calcul des KPIs pour l'Onglet 2 (Rapport Incidents) ---
    total_frames = len(frames)
    frames_intrusions = [f for f in frames if f.get("collision", False)]
    nb_intrusions = len(frames_intrusions)
    max_intrusion = max((f.get("intrusion_pct", 0.0) for f in frames), default=0.0)

    # --- Construction des cartes d'incidents (Onglet 2) ---
    cartes_incidents_html = ""
    for f in frames_intrusions:
        sec = f.get("sec", 0)
        minutes, secondes = divmod(sec, 60)
        heures, minutes = divmod(minutes, 60)
        timestamp_str = f"{heures:02d}:{minutes:02d}:{secondes:02d}"
        img_src = f.get("img_path", "")

        img_html = (
            f'<a href="{img_src}" target="_blank"><img src="{img_src}" alt="Aperçu {f.get("frame_nom")}" loading="lazy"/></a>'
            if img_src
            else '<p style="color:#64748b;">Image non disponible</p>'
        )

        cartes_incidents_html += f"""
        <div class="incident-card">
            <div class="incident-header">
                <span class="badge badge-danger">INTRUSION</span>
                <strong>Position :</strong> <span class="pk-highlight">{f.get('pk', '-')}</span> (+{f.get('dist_m', 0.0)} m) |
                <strong>Frame :</strong> {f.get('frame_nom', '-')} |
                <strong>Timestamp :</strong> {timestamp_str} ({sec}s) |
                <strong>Objet(s) :</strong> {f.get('collision_type', '-')} |
                <strong>Intrusion max :</strong> <span class="pct-highlight">{f.get('intrusion_pct', 0.0):.1f}%</span>
            </div>
            <div class="incident-body">
                {img_html}
                <p class="legend">Cliquer sur l'image pour l'ouvrir en taille réelle.</p>
            </div>
        </div>
        """

    if nb_intrusions > 0:
        contenu_incidents = cartes_incidents_html
    else:
        contenu_incidents = (
            '<div class="empty-state">'
            "Aucune intrusion détectée sur l'ensemble des frames. Voie 100% dégagée."
            "</div>"
        )

    donnees_json = json.dumps(frames, ensure_ascii=False)
    uniques_json = json.dumps(uniques, ensure_ascii=False)
    tableau_json = json.dumps(tableau_gab, ensure_ascii=False)

    html_code = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Supervision Gabarit Ferroviaire — Rapport Unifié</title>
    <style>
        :root {{
            --bg-dark: #070d19;
            --surface-dark: #131d31;
            --border-dark: #243552;
            --accent: #38bdf8;
            --danger: #ef4444;
            --safe: #22c55e;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }}
        body {{ background: var(--bg-dark); color: #f8fafc; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}

        /* --- BARRE DE NAVIGATION & ONGLETS --- */
        header {{
            background: var(--surface-dark);
            padding: 0 20px;
            height: 50px;
            border-bottom: 1px solid var(--border-dark);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-shrink: 0;
        }}
        .header-left {{ display: flex; align-items: center; gap: 24px; height: 100%; }}
        .app-title {{ font-weight: 700; font-size: 0.95rem; color: #f8fafc; }}
        .tabs-nav {{ display: flex; gap: 6px; height: 100%; align-items: flex-end; }}
        .tab-btn {{
            background: transparent;
            border: none;
            border-bottom: 3px solid transparent;
            color: #94a3b8;
            padding: 12px 16px;
            font-size: 0.85rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }}
        .tab-btn:hover {{ color: #f8fafc; background: rgba(255,255,255,0.03); }}
        .tab-btn.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
        .tab-badge {{
            background: #dc2626;
            color: #fff;
            font-size: 0.72rem;
            padding: 1px 6px;
            border-radius: 10px;
            margin-left: 6px;
        }}

        /* --- CONTENEURS D'ONGLETS --- */
        .tab-content {{ display: none; flex: 1; height: calc(100vh - 50px); overflow: hidden; }}
        .tab-content.active {{ display: flex; }}

        /* --- ONGLET 1 : MONITEUR TRACÉ RECTILIGNE --- */
        .layout-trace {{ flex: 1; display: grid; grid-template-columns: 1fr 560px; height: 100%; width: 100%; }}
        .canvas-wrapper {{ position: relative; width: 100%; height: 100%; background: #0b1526; overflow: hidden; }}
        #traceCanvas {{ width: 100%; height: 100%; cursor: grab; }}
        #traceCanvas:active {{ cursor: grabbing; }}
        .toolbar {{ position: absolute; top: 12px; left: 16px; display: flex; gap: 8px; z-index: 10; }}
        .btn {{ background: var(--surface-dark); border: 1px solid var(--border-dark); color: #fff; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-size: 0.8rem; font-weight: 600; }}
        .btn:hover {{ background: #1e3a5f; }}

        .sidebar {{ background: var(--surface-dark); border-left: 1px solid var(--border-dark); padding: 12px 16px; display: flex; flex-direction: column; gap: 8px; height: 100%; overflow: hidden; }}
        .section-title {{ color: var(--accent); font-size: 0.88rem; font-weight: 700; flex-shrink: 0; display: flex; justify-content: space-between; }}
        .summary-table {{ width: 100%; border-collapse: collapse; background: var(--bg-dark); border: 1px solid var(--border-dark); font-size: 0.74rem; flex-shrink: 0; }}
        .summary-table th, .summary-table td {{ border: 1px solid var(--border-dark); padding: 5px 6px; text-align: left; }}
        .summary-table th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}

        .alerts-scroll-box {{
            background: var(--bg-dark);
            border: 1px solid var(--border-dark);
            border-radius: 6px;
            padding: 6px 8px;
            max-height: 115px;
            min-height: 54px;
            overflow-y: auto;
            flex-shrink: 0;
            font-size: 0.78rem;
        }}
        .alerts-scroll-box::-webkit-scrollbar {{ width: 6px; }}
        .alerts-scroll-box::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 3px; }}

        .img-container {{ width: 100%; height: 245px; flex-shrink: 0; background: var(--bg-dark); border: 1px solid var(--border-dark); border-radius: 6px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
        .img-container img {{ width: 100%; height: 100%; object-fit: contain; }}
        .info-card {{ background: var(--bg-dark); border: 1px solid var(--border-dark); padding: 8px 10px; border-radius: 6px; font-size: 0.80rem; line-height: 1.45; overflow-y: auto; flex: 1; }}
        .badge-alert {{ background: rgba(239,68,68,0.15); border: 1px solid #ef4444; padding: 4px 7px; border-radius: 4px; margin-top: 4px; cursor: pointer; }}
        .badge-alert:hover {{ background: rgba(239,68,68,0.28); }}

        /* --- ONGLET 2 : RAPPORT D'INCIDENTS --- */
        #tab-incidents {{ background: #f8fafc; color: #1e293b; overflow-y: auto; padding: 24px; display: none; }}
        #tab-incidents.active {{ display: block; }}
        .report-container {{ max-width: 1100px; margin: 0 auto; }}
        .report-container h1 {{ margin-bottom: 6px; color: #0f172a; font-size: 1.6rem; }}
        .report-container h2 {{ margin: 20px 0 14px; color: #0f172a; font-size: 1.2rem; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 20px 0; }}
        .kpi-card {{ background: #fff; padding: 18px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .kpi-title {{ font-size: 0.82rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; }}
        .kpi-value {{ font-size: 1.8rem; font-weight: 700; margin-top: 6px; color: #0f172a; }}
        .kpi-value.danger {{ color: #dc2626; }}

        .incident-card {{ background: #fff; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 24px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.04); }}
        .incident-header {{ background: #f1f5f9; padding: 12px 18px; font-size: 0.92rem; border-bottom: 1px solid #e2e8f0; line-height: 1.5; }}
        .incident-body {{ padding: 16px; text-align: center; }}
        .incident-body img {{ max-width: 72%; max-height: 400px; border-radius: 6px; border: 1px solid #cbd5e1; }}
        .legend {{ font-size: 0.8rem; color: #64748b; margin-top: 8px; }}
        .badge {{ padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; color: #fff; display: inline-block; margin-right: 8px; }}
        .badge-danger {{ background: #dc2626; }}
        .pk-highlight {{ font-weight: bold; color: #0284c7; }}
        .pct-highlight {{ color: #b91c1c; font-weight: bold; }}
        .empty-state {{ background: #fff; padding: 32px; text-align: center; border-radius: 8px; border: 1px dashed #cbd5e1; color: #16a34a; font-weight: 600; }}
    </style>
</head>
<body>
    <header>
        <div class="header-left">
            <div class="app-title">Analyse Gabarit Ferroviaire</div>
            <nav class="tabs-nav">
                <button class="tab-btn active" onclick="switchTab('trace', this)">
                    1. Tracé Rectiligne & 3 Gabarits
                </button>
                <button class="tab-btn" onclick="switchTab('incidents', this)">
                    2. Rapport d'Intrusions <span class="tab-badge">{nb_intrusions}</span>
                </button>
            </nav>
        </div>
        <div id="headerHint" style="font-weight:400; font-size:0.82rem; color:#94a3b8;">
            Zoom : Molette | Déplacement : Clic maintenu
        </div>
    </header>

    <!-- ===================================================================== -->
    <!-- ONGLET 1 : MONITEUR INTERACTIF DU TRACÉ RECTILIGNE                    -->
    <!-- ===================================================================== -->
    <div id="tab-trace" class="tab-content active">
        <div class="layout-trace">
            <div class="canvas-wrapper">
                <div class="toolbar">
                    <button class="btn" onclick="zoomIn()">Zoom +</button>
                    <button class="btn" onclick="zoomOut()">Zoom -</button>
                    <button class="btn" onclick="resetView()">Réinitialiser vue</button>
                </div>
                <canvas id="traceCanvas"></canvas>
            </div>
            <div class="sidebar">
                <div class="section-title">
                    <span>Synthèse par Type de Gabarit</span>
                    <span style="font-weight:400; font-size:0.74rem; color:#94a3b8;">details_index_par_gabarit.csv</span>
                </div>
                <table class="summary-table" id="gabaritTable">
                    <thead>
                        <tr>
                            <th>Gabarit</th>
                            <th>Objets</th>
                            <th>Répartition</th>
                            <th>Trajet</th>
                            <th>Max</th>
                            <th>Zone PK</th>
                        </tr>
                    </thead>
                    <tbody></tbody>
                </table>

                <div class="section-title"><span>Intrusions Uniques Danger (<span id="countUniques">0</span>)</span></div>
                <div class="alerts-scroll-box" id="uniqueSummaryBox"></div>

                <div class="section-title"><span>Vérification de l'Image</span></div>
                <div class="img-container" id="imgBox">
                    <span style="color:#64748b; font-size:0.85rem;">Cliquez sur une boîte ou une alerte</span>
                </div>
                <div class="info-card" id="infoBox">
                    Sélectionnez une portion du tracé pour inspecter l'image (végétation intruse surlignée en rouge).
                </div>
            </div>
        </div>
    </div>

    <!-- ===================================================================== -->
    <!-- ONGLET 2 : RAPPORT DÉTAILLÉ DES INCIDENTS                             -->
    <!-- ===================================================================== -->
    <div id="tab-incidents" class="tab-content">
        <div class="report-container">
            <h1>Rapport Intrusions</h1>
            <p style="color: #64748b;">Détection d'intrusions dans le gabarit ferroviaire (Danger +0.0 m).</p>
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-title">Frames analysées</div>
                    <div class="kpi-value">{total_frames}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Intrusions détectées</div>
                    <div class="kpi-value {'danger' if nb_intrusions > 0 else ''}">{nb_intrusions}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Intrusion maximale</div>
                    <div class="kpi-value {'danger' if max_intrusion > 0 else ''}">{max_intrusion:.1f}%</div>
                </div>
            </div>
            <h2>Détail des Intrusions ({nb_intrusions})</h2>
            {contenu_incidents}
        </div>
    </div>

    <script>
        // --- GESTION DES ONGLETS ---
        function switchTab(tabName, btnElement) {{
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

            btnElement.classList.add('active');
            document.getElementById('tab-' + tabName).classList.add('active');

            const hint = document.getElementById('headerHint');
            if (tabName === 'trace') {{
                hint.textContent = 'Zoom : Molette | Déplacement : Clic maintenu';
                resize(); // Recalcule la taille du canvas après affichage
            }} else {{
                hint.textContent = 'Vue chronologique des incidents détectés';
            }}
        }}

        // --- LOGIQUE DU MONITEUR INTERACTIF (ONGLET 1) ---
        const DATA = {donnees_json};
        const UNIQUES = {uniques_json};
        const TABLEAU_GAB = {tableau_json};

        const canvas = document.getElementById('traceCanvas');
        const ctx = canvas.getContext('2d');

        let zoom = 1.0;
        let panX = 0;
        let panY = 40;
        let isDragging = false;
        let startX, startY;
        let selectedIdx = null;

        const largBox = 44;
        const stepY = 28;

        function renderGabaritTable() {{
            const tbody = document.querySelector('#gabaritTable tbody');
            tbody.innerHTML = TABLEAU_GAB.map(r => {{
                const color = r.gabarit.includes('Danger') ? '#ef4444' : (r.gabarit.includes('Warning') ? '#f59e0b' : '#eab308');
                const detail = `P:${{r.nb_personnes}} V:${{r.nb_voitures}} Vég:${{r.nb_vegetation}} (${{r.nb_mobiles}} mob.)`;
                const maxTxt = r.gabarit.includes('Danger') ? `${{r.intrusion_max}}%` : '-';
                return `<tr>
                    <td style="color:${{color}}; font-weight:600;">${{r.gabarit}}</td>
                    <td style="font-weight:700;">${{r.total_objets}}</td>
                    <td>${{detail}}</td>
                    <td>${{r.frames_pct}}%</td>
                    <td>${{maxTxt}}</td>
                    <td style="color:#cbd5e1;">${{r.pk_zone}}</td>
                </tr>`;
            }}).join('');
        }}

        function renderUniqueSummary() {{
            document.getElementById('countUniques').textContent = UNIQUES.length;
            const box = document.getElementById('uniqueSummaryBox');
            if (UNIQUES.length === 0) {{
                box.innerHTML = `<div style="color:#22c55e; font-weight:600; padding:4px 0;">Aucune intrusion directe dans le Gabarit normal / Danger.</div>`;
                return;
            }}
            let html = '';
            UNIQUES.forEach(u => {{
                const dureeLabel = u.duree_frames === 1 ? "1 frame" : `${{u.duree_frames}} frames`;
                html += `<div class="badge-alert" onclick="selectFrame(${{u.frame_debut}})">
                    <strong>${{u.id}} (${{u.type}})</strong> — ${{dureeLabel}} (F${{u.frame_debut}} → F${{u.frame_fin}}) | Max : ${{u.intrusion_max_pct}}%
                </div>`;
            }});
            box.innerHTML = html;
        }}

        function resize() {{
            if (!canvas.parentElement) return;
            canvas.width = canvas.parentElement.clientWidth;
            canvas.height = canvas.parentElement.clientHeight;
            draw();
        }}

        function draw() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.save();
            ctx.translate(canvas.width / 2 + panX, panY);
            ctx.scale(zoom, zoom);

            const cx = 0;

            DATA.forEach((d, i) => {{
                const yTop = i * stepY;
                const yMid = yTop + stepY / 2;

                const totalMob = d.nb_personnes + d.nb_voitures;
                if (totalMob > 0) {{
                    const r = (largBox / 2) + (totalMob * 10);
                    ctx.beginPath();
                    ctx.ellipse(cx, yMid, r, stepY / 2 + 4, 0, 0, Math.PI * 2);
                    ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
                    ctx.fill();
                    ctx.strokeStyle = '#38bdf8';
                    ctx.stroke();
                }}

                if (d.pct_vegetation > 0) {{
                    const hBar = stepY * (Math.min(100, d.pct_vegetation) / 100);
                    ctx.fillStyle = '#22c55e';
                    ctx.fillRect(cx - largBox / 2 - 8, yTop + (stepY - hBar), 5, hBar);
                }}

                if (d.collision) {{
                    ctx.fillStyle = '#ef4444';
                }} else if (d.zone_alerte.includes('Warning')) {{
                    ctx.fillStyle = '#f59e0b';
                }} else if (d.zone_alerte.includes('Vigilance')) {{
                    ctx.fillStyle = '#eab308';
                }} else {{
                    ctx.fillStyle = '#0284c7';
                }}
                ctx.fillRect(cx - largBox / 2, yTop, largBox, stepY);

                ctx.strokeStyle = (i === selectedIdx) ? '#facc15' : 'rgba(255, 255, 255, 0.4)';
                ctx.lineWidth = (i === selectedIdx) ? 3 : 1;
                ctx.strokeRect(cx - largBox / 2, yTop, largBox, stepY);

                if (i % 5 === 0 || d.collision || d.zone_alerte !== 'Dégagé') {{
                    ctx.fillStyle = d.collision ? '#ef4444' : (d.zone_alerte !== 'Dégagé' ? '#f59e0b' : '#94a3b8');
                    ctx.font = '11px sans-serif';
                    let label = `${{d.pk}} (${{d.sec}}s)`;
                    if (d.collision) {{
                        label += ` - ⚠ ${{d.collision_type}}`;
                    }} else if (d.zone_alerte !== 'Dégagé') {{
                        label += ` - ⚡ ${{d.zone_alerte}}`;
                    }}
                    ctx.fillText(label, largBox / 2 + 14, yMid + 4);
                }}
            }});

            ctx.restore();
        }}

        function selectFrame(i) {{
            selectedIdx = i;
            draw();

            const d = DATA[i];
            const imgBox = document.getElementById('imgBox');
            const infoBox = document.getElementById('infoBox');

            if (d.img_path) {{
                imgBox.innerHTML = `<a href="${{d.img_path}}" target="_blank" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;"><img src="${{d.img_path}}" alt="${{d.frame_nom}}"></a>`;
            }} else {{
                imgBox.innerHTML = `<span style="color:#64748b; font-size:0.85rem;">Image absente (${{d.frame_nom}})</span>`;
            }}

            let statutHtml = '<span style="color:#22c55e; font-weight:700;">VOIE LIBRE</span>';
            if (d.collision) {{
                statutHtml = `<span style="color:#ef4444; font-weight:700;">DANGER / COLLISION (${{d.collision_type}})</span>`;
            }} else if (d.zone_alerte !== 'Dégagé') {{
                statutHtml = `<span style="color:#f59e0b; font-weight:700;">${{d.zone_alerte}}</span>`;
            }}

            infoBox.innerHTML = `
                <div><strong>Frame :</strong> ${{d.frame_nom}} (${{d.sec}}s) | <strong>PK :</strong> ${{d.pk}} (${{d.dist_m}} m)</div>
                <div><strong>Statut :</strong> ${{statutHtml}} | <strong>Intrusion max :</strong> ${{d.intrusion_pct}} %</div>
                <div><strong>Personnes :</strong> ${{d.nb_personnes}} | <strong>Véhicules :</strong> ${{d.nb_voitures}} | <strong>Végétation :</strong> ${{d.pct_vegetation}} %</div>
            `;
        }}

        canvas.addEventListener('click', (e) => {{
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;

            const worldX = (mouseX - (canvas.width / 2 + panX)) / zoom;
            const worldY = (mouseY - panY) / zoom;

            if (worldX >= -largBox / 2 - 20 && worldX <= largBox / 2 + 220) {{
                const idx = Math.floor(worldY / stepY);
                if (idx >= 0 && idx < DATA.length) {{
                    selectFrame(idx);
                }}
            }}
        }});

        canvas.addEventListener('wheel', (e) => {{
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.12 : 0.88;
            zoom = Math.max(0.3, Math.min(4.0, zoom * factor));
            draw();
        }});

        canvas.addEventListener('mousedown', (e) => {{
            isDragging = true;
            startX = e.clientX - panX;
            startY = e.clientY - panY;
        }});
        window.addEventListener('mouseup', () => isDragging = false);
        window.addEventListener('mousemove', (e) => {{
            if (isDragging) {{
                panX = e.clientX - startX;
                panY = e.clientY - startY;
                draw();
            }}
        }});

        function zoomIn() {{ zoom = Math.min(4.0, zoom * 1.25); draw(); }}
        function zoomOut() {{ zoom = Math.max(0.3, zoom / 1.25); draw(); }}
        function resetView() {{ zoom = 1.0; panX = 0; panY = 40; draw(); }}

        window.addEventListener('resize', resize);
        window.onload = () => {{ renderGabaritTable(); renderUniqueSummary(); resize(); if (DATA.length > 0) selectFrame(0); }};
    </script>
</body>
</html>
"""
    with open(chemin_sortie, "w", encoding="utf-8") as f:
        f.write(html_code)
    print(f"[SUCCES] Rapport HTML unifié (2 onglets) généré : {chemin_sortie}")
    return chemin_sortie