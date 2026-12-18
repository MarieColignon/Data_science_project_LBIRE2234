// =============================================================================
// 0. CORRECTION DES BULLES EXPLICATIVES (?) — CSS + POSITIONNEMENT + CLIC
// =============================================================================
(function initialiserBullesExplicatives() {
    if (!document.getElementById("fix-info-bubbles-style")) {
        const style = document.createElement("style");
        style.id = "fix-info-bubbles-style";
        style.textContent = `
            .info-bubble {
                position: relative;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 17px;
                height: 17px;
                border-radius: 50%;
                background-color: #ffffff;
                border: 1.5px solid #0066cc;
                color: #0066cc;
                font-size: 11px;
                font-weight: bold;
                line-height: 1;
                cursor: help;
                flex-shrink: 0;
                box-sizing: border-box;
                user-select: none;
                transition: background-color 0.2s, transform 0.15s;
            }
            .info-bubble:hover,
            .info-bubble.active {
                background-color: #e6f2ff;
                transform: scale(1.08);
                z-index: 500;
            }
            .info-bubble .info-tooltip {
                visibility: hidden;
                opacity: 0;
                position: absolute;
                bottom: calc(100% + 9px);
                left: 50%;
                transform: translateX(-50%);
                background-color: #1e3a5f;
                color: #ffffff;
                font-weight: normal;
                font-size: 12.5px;
                line-height: 1.4;
                padding: 8px 12px;
                border-radius: 6px;
                width: max-content;
                max-width: 270px;
                white-space: pre-line;
                text-align: left;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
                z-index: 9999;
                pointer-events: none;
                transition: opacity 0.15s ease;
            }
            .info-bubble .info-tooltip.tooltip-wide {
                max-width: 330px;
            }
            .info-bubble .info-tooltip::after {
                content: "";
                position: absolute;
                top: 100%;
                left: 50%;
                margin-left: -5px;
                border-width: 5px;
                border-style: solid;
                border-color: #1e3a5f transparent transparent transparent;
            }
            .info-bubble:hover .info-tooltip,
            .info-bubble.active .info-tooltip {
                visibility: visible;
                opacity: 1;
            }
            .info-bubble.align-right .info-tooltip {
                left: auto;
                right: -8px;
                transform: none;
            }
            .info-bubble.align-right .info-tooltip::after {
                left: auto;
                right: 11px;
                margin-left: 0;
            }
            .info-bubble.align-left .info-tooltip {
                left: -8px;
                right: auto;
                transform: none;
            }
            .info-bubble.align-left .info-tooltip::after {
                left: 11px;
                margin-left: 0;
            }
        `;
        document.head.appendChild(style);
    }

    function ajusterPositionBulle(bubble) {
        const tooltip = bubble.querySelector(".info-tooltip");
        if (!tooltip) return;
        bubble.classList.remove("align-left", "align-right");
        const rect = tooltip.getBoundingClientRect();
        if (rect.right > window.innerWidth - 12) {
            bubble.classList.add("align-right");
        } else if (rect.left < 12) {
            bubble.classList.add("align-left");
        }
    }

    document.querySelectorAll(".info-bubble").forEach((bubble) => {
        bubble.addEventListener("mouseenter", () => ajusterPositionBulle(bubble));
        bubble.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            const etaitActive = bubble.classList.contains("active");
            document.querySelectorAll(".info-bubble.active").forEach((b) => b.classList.remove("active"));
            if (!etaitActive) {
                ajusterPositionBulle(bubble);
                bubble.classList.add("active");
            }
        });
    });

    document.addEventListener("click", () => {
        document.querySelectorAll(".info-bubble.active").forEach((b) => b.classList.remove("active"));
    });
})();


// =============================================================================
// 1. ICÔNES SVG ET ZONE DE DÉPÔT VIDÉO
// =============================================================================
const SVG_ICONE_FICHIER = `
    <svg class="file-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
        <polyline points="14 2 14 8 20 8"></polyline>
        <polygon points="10 12 15 15 10 18 10 12" fill="currentColor"></polygon>
    </svg>
`;

const SVG_ICONE_CSV = `
    <svg class="csv-icon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
        <path d="M28 4H12a4 4 0 0 0-4 4v32a4 4 0 0 0 4 4h24a4 4 0 0 0 4-4V16z"></path>
        <polyline points="28 4 28 16 40 16"></polyline>
        <rect x="10" y="24" width="28" height="13" rx="3" fill="currentColor" stroke="none"></rect>
        <text x="24" y="33.5" text-anchor="middle" fill="#ffffff" stroke="none" font-family="Segoe UI, sans-serif" font-size="9.5" font-weight="bold">.csv</text>
    </svg>
`;

const dropZone = document.getElementById('drag_and_drop');
dropZone.innerHTML = SVG_ICONE_FICHIER;


// =============================================================================
// 2. GESTION DE LA RÉSOLUTION PERSONNALISÉE
// =============================================================================
const selectResolution = document.getElementById('select-resolution');
const customResolutionBox = document.getElementById('custom-resolution-box');
const inputResLargeur = document.getElementById('input-res-largeur');
const inputResHauteur = document.getElementById('input-res-hauteur');

function basculerCustomResolution() {
    customResolutionBox.style.display = (selectResolution.value === 'Personnalisé') ? 'flex' : 'none';
}


// =============================================================================
// 3. GESTION DE LA DÉTECTION D'OBJETS (PAR DÉFAUT / PERSONNALISÉ : YOLO26 & YOLOE)
// =============================================================================
const customBox = document.getElementById('detection_personnalisee_box');

const CLASSES_COCO_DEFAUT = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "chair",
    "cat", "dog", "horse", "sheep", "cow", "traffic light", "umbrella"
];

const MOTS_YOLOE_DEFAUT = [
    "utility pole", "electricity pylon tower", "pylon", "traffic sign",
    "railway signal", "level crossing barrier", "awning", "wooden box"
];

const NOMS_CLASSES_COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
];

const CLASSES_YOLO26 = NOMS_CLASSES_COCO.map((nom, id) => ({
    id: id,
    nom: nom,
    selected: CLASSES_COCO_DEFAUT.includes(nom)
}));

const yolo26Trigger = document.getElementById('yolo26-trigger');
const yolo26List = document.getElementById('yolo26-list');
const yolo26SelectedText = document.getElementById('yolo26-selected-text');

function actualiserTexteYolo26() {
    const actives = CLASSES_YOLO26.filter(c => c.selected).map(c => c.nom);
    if (actives.length === 0) {
        yolo26SelectedText.innerText = "Aucune sélectionnée";
    } else if (actives.length <= 3) {
        yolo26SelectedText.innerText = actives.join(", ");
    } else {
        yolo26SelectedText.innerText = `${actives.slice(0, 3).join(", ")} (+${actives.length - 3})`;
    }
}

CLASSES_YOLO26.forEach((item) => {
    const row = document.createElement('label');
    row.className = 'yolo26-option';

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = item.selected;

    checkbox.onchange = () => {
        item.selected = checkbox.checked;
        actualiserTexteYolo26();
        // Passe automatiquement le radio sur "Personnalisé" si l'utilisateur modifie les classes
        const radioPerso = document.querySelector('input[name="mode-detection"][value="Personnalisé"]');
        if (radioPerso && !radioPerso.checked) {
            radioPerso.checked = true;
        }
    };

    const span = document.createElement('span');
    span.innerText = `${item.id}: ${item.nom}`;

    row.appendChild(checkbox);
    row.appendChild(span);
    row.onclick = (e) => e.stopPropagation();

    yolo26List.appendChild(row);
});

actualiserTexteYolo26();

yolo26Trigger.onclick = (e) => {
    e.stopPropagation();
    selectList.style.display = 'none';
    yolo26List.style.display = yolo26List.style.display === 'block' ? 'none' : 'block';
};

// Sous-fenêtre YOLOE
let motsPersonnalises = [...MOTS_YOLOE_DEFAUT];
const inputMot = document.getElementById('input-mot');
const listeMotsDiv = document.getElementById('liste-mots');

inputMot.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        e.preventDefault();
        ajouterMot();
    }
});

function ajouterMot() {
    const mot = inputMot.value.trim();
    if (mot && !motsPersonnalises.includes(mot)) {
        motsPersonnalises.push(mot);
        afficherListeMots();
        const radioPerso = document.querySelector('input[name="mode-detection"][value="Personnalisé"]');
        if (radioPerso && !radioPerso.checked) {
            radioPerso.checked = true;
        }
    }
    inputMot.value = "";
    inputMot.focus();
}

function supprimerMot(index) {
    motsPersonnalises.splice(index, 1);
    afficherListeMots();
    const radioPerso = document.querySelector('input[name="mode-detection"][value="Personnalisé"]');
    if (radioPerso && !radioPerso.checked) {
        radioPerso.checked = true;
    }
}

function afficherListeMots() {
    listeMotsDiv.innerHTML = "";
    motsPersonnalises.forEach((mot, index) => {
        const tag = document.createElement('div');
        tag.className = 'mot-tag';
        tag.innerHTML = `<span>${mot}</span><span class="supprimer-mot" onclick="supprimerMot(${index})">×</span>`;
        listeMotsDiv.appendChild(tag);
    });
}

function basculerDetection() {
    const mode = document.querySelector('input[name="mode-detection"]:checked').value;
    if (mode === 'Personnalisé') {
        customBox.style.display = 'flex';
    } else {
        // Cache les paramètres d'objets quand "Par défaut" est coché
        customBox.style.display = 'none';

        // Restaure les valeurs par défaut en arrière-plan
        const checkboxes = yolo26List.querySelectorAll('input[type="checkbox"]');
        CLASSES_YOLO26.forEach((item, idx) => {
            item.selected = CLASSES_COCO_DEFAUT.includes(item.nom);
            if (checkboxes[idx]) checkboxes[idx].checked = item.selected;
        });
        actualiserTexteYolo26();

        motsPersonnalises = [...MOTS_YOLOE_DEFAUT];
        afficherListeMots();

        document.getElementById('input-confiance-yolo26').value = 60;
        document.getElementById('input-confiance-yoloe').value = 40;
    }
}

afficherListeMots();
basculerDetection();


// =============================================================================
// 4. GESTION DU GABARIT FERROVIAIRE
// =============================================================================
const gabaritDimensionsBox = document.getElementById('gabarit_dimensions_box');
const gabaritCsvBox = document.getElementById('gabarit_csv_box');
const gabaritDropZone = document.getElementById('gabarit_drop_zone');
const gabaritFileInput = document.getElementById('gabarit-file-input');
let fichierGabaritCsv = null;

gabaritDropZone.innerHTML = SVG_ICONE_CSV;

function basculerGabarit() {
    const mode = document.querySelector('input[name="mode-gabarit"]:checked').value;
    gabaritDimensionsBox.style.display = (mode === 'Dimensions personnalisées') ? 'flex' : 'none';
    gabaritCsvBox.style.display = (mode === 'Profil CSV') ? 'flex' : 'none';
}

gabaritDropZone.onclick = () => gabaritFileInput.click();
gabaritFileInput.onchange = (e) => chargerCsvGabarit(e.target.files[0]);

gabaritDropZone.ondragover = (e) => { e.preventDefault(); gabaritDropZone.classList.add('dragover'); };
gabaritDropZone.ondragleave = () => gabaritDropZone.classList.remove('dragover');
gabaritDropZone.ondrop = (e) => {
    e.preventDefault();
    gabaritDropZone.classList.remove('dragover');
    chargerCsvGabarit(e.dataTransfer.files[0]);
};

function chargerCsvGabarit(file) {
    if (!file) return;
    fichierGabaritCsv = file;
    gabaritDropZone.innerHTML = `<strong>${file.name}</strong>`;
}


// =============================================================================
// 5. PAYS (AFRIQUE + BELGIQUE) ET STANDARDS FERROVIAIRES AUTOMATIQUES
// =============================================================================
const donneesPays = {
    "Europe": [
        { nom: "Belgique", code: "be", iso3: "BEL" }
    ],
    "Afrique": [
        { nom: "Algérie", code: "dz", iso3: "DZA" }, { nom: "Angola", code: "ao", iso3: "AGO" },
        { nom: "Bénin", code: "bj", iso3: "BEN" }, { nom: "Botswana", code: "bw", iso3: "BWA" },
        { nom: "Burkina Faso", code: "bf", iso3: "BFA" }, { nom: "Burundi", code: "bi", iso3: "BDI" },
        { nom: "Cameroun", code: "cm", iso3: "CMR" }, { nom: "Cap-Vert", code: "cv", iso3: "CPV" },
        { nom: "République centrafricaine", code: "cf", iso3: "CAF" }, { nom: "Tchad", code: "td", iso3: "TCD" },
        { nom: "Comores", code: "km", iso3: "COM" }, { nom: "Congo (Brazzaville)", code: "cg", iso3: "COG" },
        { nom: "Congo (RDC)", code: "cd", iso3: "COD" }, { nom: "Djibouti", code: "dj", iso3: "DJI" },
        { nom: "Égypte", code: "eg", iso3: "EGY" }, { nom: "Guinée équatoriale", code: "gq", iso3: "GNQ" },
        { nom: "Érythrée", code: "er", iso3: "ERI" }, { nom: "Eswatini", code: "sz", iso3: "SWZ" },
        { nom: "Éthiopie", code: "et", iso3: "ETH" }, { nom: "Gabon", code: "ga", iso3: "GAB" },
        { nom: "Gambie", code: "gm", iso3: "GMB" }, { nom: "Ghana", code: "gh", iso3: "GHA" },
        { nom: "Guinée", code: "gn", iso3: "GIN" }, { nom: "Guinée-Bissau", code: "gw", iso3: "GNB" },
        { nom: "Côte d'Ivoire", code: "ci", iso3: "CIV" }, { nom: "Kenya", code: "ke", iso3: "KEN" },
        { nom: "Lesotho", code: "ls", iso3: "LSO" }, { nom: "Liberia", code: "lr", iso3: "LBR" },
        { nom: "Libye", code: "ly", iso3: "LBY" }, { nom: "Madagascar", code: "mg", iso3: "MDG" },
        { nom: "Malawi", code: "mw", iso3: "MWI" }, { nom: "Mali", code: "ml", iso3: "MLI" },
        { nom: "Mauritanie", code: "mr", iso3: "MRT" }, { nom: "Maurice", code: "mu", iso3: "MUS" },
        { nom: "Maroc", code: "ma", iso3: "MAR" }, { nom: "Mozambique", code: "mz", iso3: "MOZ" },
        { nom: "Namibie", code: "na", iso3: "NAM" }, { nom: "Niger", code: "ne", iso3: "NER" },
        { nom: "Nigeria", code: "ng", iso3: "NGA" }, { nom: "Rwanda", code: "rw", iso3: "RWA" },
        { nom: "Sao Tomé-et-Principe", code: "st", iso3: "STP" }, { nom: "Sénégal", code: "sn", iso3: "SEN" },
        { nom: "Seychelles", code: "sc", iso3: "SYC" }, { nom: "Sierra Leone", code: "sl", iso3: "SLE" },
        { nom: "Somalie", code: "so", iso3: "SOM" }, { nom: "Afrique du Sud", code: "za", iso3: "ZAF" },
        { nom: "Soudan du Sud", code: "ss", iso3: "SSD" }, { nom: "Soudan", code: "sd", iso3: "SDN" },
        { nom: "Tanzanie", code: "tz", iso3: "TZA" }, { nom: "Togo", code: "tg", iso3: "TGO" },
        { nom: "Tunisie", code: "tn", iso3: "TUN" }, { nom: "Ouganda", code: "ug", iso3: "UGA" },
        { nom: "Zambie", code: "zm", iso3: "ZMB" }, { nom: "Zimbabwe", code: "zw", iso3: "ZWE" }
    ]
};

let paysActuel = "Algérie";
let iso3Actuel = "DZA";
const selectTrigger = document.getElementById('select-trigger');
const selectList = document.getElementById('select-list');
const selectedDisplay = document.getElementById('selected-display');
const selectStandard = document.getElementById('select-standard');
const customRailBox = document.getElementById('custom-rail-box');
const inputCustomRail = document.getElementById('input-custom-rail');
const standardAutoInfo = document.getElementById('standard-auto-info');

function basculerCustomRail() {
    const estCustom = (selectStandard.value === 'Personnalisé');
    customRailBox.style.display = estCustom ? 'flex' : 'none';

    if (!estCustom) {
        const matchMm = selectStandard.value.match(/(\d+)\s*mm/);
        if (matchMm) {
            inputCustomRail.value = matchMm[1];
        }
        if (standardAutoInfo) {
            standardAutoInfo.style.color = "#198754";
            standardAutoInfo.innerText = `✓ Écartement appliqué (${paysActuel}) : ${selectStandard.value}`;
        }
    } else if (standardAutoInfo) {
        const nbStandardsPays = (typeof standardsParIso3 !== "undefined" && standardsParIso3[iso3Actuel])
            ? standardsParIso3[iso3Actuel].length
            : 0;
        if (nbStandardsPays === 0) {
            standardAutoInfo.style.color = "#b35900";
            standardAutoInfo.innerText = `Aucun réseau répertorié pour ${paysActuel} (saisie manuelle en mm).`;
        } else {
            standardAutoInfo.style.color = "#527a9e";
            standardAutoInfo.innerText = "Saisie manuelle personnalisée activée.";
        }
    }
}

function mettreAJourStandards(codeIso3) {
    selectStandard.innerHTML = "";
    const listeStandards = (typeof standardsParIso3 !== "undefined" && standardsParIso3[codeIso3])
        ? standardsParIso3[codeIso3]
        : [];

    listeStandards.forEach(std => {
        const opt = document.createElement('option');
        opt.value = std;
        opt.innerText = std;
        selectStandard.appendChild(opt);
    });

    const optCustom = document.createElement('option');
    optCustom.value = "Personnalisé";
    optCustom.innerText = "Personnalisé (préciser en mm)...";
    selectStandard.appendChild(optCustom);

    if (listeStandards.length > 0) {
        selectStandard.selectedIndex = 0;
    } else {
        selectStandard.value = "Personnalisé";
    }

    basculerCustomRail();
}

mettreAJourStandards(iso3Actuel);

for (const [continent, paysListe] of Object.entries(donneesPays)) {
    const groupLabel = document.createElement('div');
    groupLabel.className = 'select-group-label';
    groupLabel.innerText = continent;
    selectList.appendChild(groupLabel);

    paysListe.forEach(pays => {
        const option = document.createElement('div');
        option.className = 'select-option';
        option.innerHTML = `<img src="https://flagcdn.com/w40/${pays.code}.png" class="flag-icon"><span>${pays.nom}</span>`;
        
        option.onclick = () => {
            paysActuel = pays.nom;
            iso3Actuel = pays.iso3;
            selectedDisplay.innerHTML = `<img src="https://flagcdn.com/w40/${pays.code}.png" class="flag-icon"><span>${pays.nom}</span>`;
            selectList.style.display = 'none';
            mettreAJourStandards(pays.iso3);
        };
        selectList.appendChild(option);
    });
}

selectTrigger.onclick = (e) => {
    e.stopPropagation();
    yolo26List.style.display = 'none';
    selectList.style.display = selectList.style.display === 'block' ? 'none' : 'block';
};
document.addEventListener('click', () => {
    selectList.style.display = 'none';
    yolo26List.style.display = 'none';
});


// =============================================================================
// 6. SYNCHRONISATION DES CASES À COCHER DU PIPELINE
// =============================================================================
const CHECKBOX_MAP = {
    "chk-rails": "activer_detection_rails",
    "chk-rails-yolo": "methode_rails_yolo",
    "chk-rails-deeplab": "methode_rails_deeplab",
    "chk-objets": "activer_detection_objets",
    "chk-yoloe": "yoloe",
    "chk-segformer": "segformer",
    "chk-veg": "masque_vegetation",
    "chk-hab": "masque_habitation",
    "chk-infra": "masque_infrastructure",
    "chk-cartes-prof": "cartes_profondeur",
    "chk-3d": "utiliser_3d",
    "chk-gabarit-2d": "gabarit_2d_sol",
    "chk-evolution": "evolution_temporelle",
    "chk-video": "generer_video"
};

(function initialiserModulesPipeline() {
    function lierParentEnfants(parentId, enfantsIds) {
        const parent = document.getElementById(parentId);
        if (!parent) return;
        const maj = () => {
            enfantsIds.forEach(id => {
                const el = document.getElementById(id);
                if (el) el.disabled = !parent.checked;
            });
        };
        parent.addEventListener("change", maj);
        maj();
    }

    lierParentEnfants("chk-rails", ["chk-rails-yolo", "chk-rails-deeplab"]);
    lierParentEnfants("chk-objets", ["chk-yoloe"]);
    lierParentEnfants("chk-segformer", ["chk-veg", "chk-hab", "chk-infra"]);

    const badge = document.getElementById("pipeline-summary-badge");
    const details = document.getElementById("details-pipeline-modules");
    const allIds = Object.keys(CHECKBOX_MAP);

    function majBadge() {
        const actifs = allIds.filter(id => document.getElementById(id)?.checked).length;
        const fleche = details && details.open ? "▲" : "▼";
        if (badge) {
            badge.textContent = (actifs === allIds.length)
                ? `Tout activé (${actifs}/${allIds.length}) ${fleche}`
                : `${actifs}/${allIds.length} activés ${fleche}`;
        }
    }

    allIds.forEach(id => document.getElementById(id)?.addEventListener("change", majBadge));
    details?.addEventListener("toggle", majBadge);
    majBadge();
})();


// =============================================================================
// 7. DRAG & DROP VIDÉO + SÉLECTION DOSSIER OUTPUT + FILE D'ATTENTE
// =============================================================================
const fileInput = document.getElementById('file-input');
const gpsFileInput = document.getElementById('gps-file-input');
const inputNom = document.getElementById('video-nom');
const outputDirInput = document.getElementById('output-dir-input');
const outputFolderNameInput = document.getElementById('output-folder-name');
const info = document.getElementById('info');
const btnAnalyse = document.getElementById('btn_lancer_analyse');
const queueBox = document.getElementById('queue-box');
const queueList = document.getElementById('queue-list');
const outputBox = document.getElementById('output-box');
const outputPathInput = document.getElementById('output-path-input');
const btnCopyOutput = document.getElementById('btn-copy-output');
let fichierPret = null;
let intervalleSuivi = null;

function choisirDossierOutput() {
    fetch('/choisir_dossier', { method: 'POST' })
        .then(res => res.json())
        .then(data => {
            if (data.erreur) {
                info.style.color = "#cc0000";
                info.innerText = data.erreur;
            } else if (!data.annule && data.dossier_output) {
                outputDirInput.value = data.dossier_output;
                info.style.color = "#0066cc";
                info.innerText = `Dossier de destination sélectionné : ${data.dossier_output}`;
            }
        })
        .catch(err => {
            info.style.color = "#cc0000";
            info.innerText = "Impossible d'ouvrir l'explorateur : " + err;
        });
}

dropZone.onclick = () => fileInput.click();
fileInput.onchange = (e) => selectionnerVideo(e.target.files[0]);

dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add('dragover'); };
dropZone.ondragleave = () => dropZone.classList.remove('dragover');
dropZone.ondrop = (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    selectionnerVideo(e.dataTransfer.files[0]);
};

function selectionnerVideo(file) {
    if (!file) return;
    fichierPret = file;
    info.innerText = "";
    const nomSansExt = file.name.replace(/\.[^/.]+$/, "");
    inputNom.value = nomSansExt;
    dropZone.innerHTML = `<span class="nom-fichier-affiche">${file.name}</span>`;
}

function actualiserAffichageFileAttente(videosNoms) {
    btnAnalyse.innerText = `Lancer l'analyse (${videosNoms.length})`;
    if (videosNoms.length > 0) {
        queueBox.style.display = 'block';
        queueList.innerHTML = videosNoms.map(nom => `<li>${nom}</li>`).join('');
    } else {
        queueBox.style.display = 'none';
        queueList.innerHTML = '';
    }
}

function envoyerVideo() {
    if (!fichierPret) {
        info.style.color = "#cc0000";
        info.innerText = "Veuillez d'abord sélectionner une vidéo.";
        return;
    }

    const nomChoisiFinal = inputNom.value.trim() || fichierPret.name.replace(/\.[^/.]+$/, "");
    const dossierParentOutput = outputDirInput ? outputDirInput.value.trim() : "";
    const nomDossierOutput = outputFolderNameInput ? outputFolderNameInput.value.trim() : "";

    const modeDetection = document.querySelector('input[name="mode-detection"]:checked').value;
    const yolo26ClassesChoisies = CLASSES_YOLO26.filter(c => c.selected).map(c => c.nom);
    const yolo26ConfiancePct = document.getElementById('input-confiance-yolo26').value;
    const yoloeConfiancePct = document.getElementById('input-confiance-yoloe').value;

    const modeGabarit = document.querySelector('input[name="mode-gabarit"]:checked').value;
    const facteurLargeur = document.getElementById('input-facteur-largeur').value;
    const facteurHauteur = document.getElementById('input-facteur-hauteur').value;
    const frameDiviseur = document.getElementById('input-frame-diviseur').value.trim();

    let resolutionVideo = selectResolution.value;
    if (resolutionVideo === 'Personnalisé') {
        const resW = inputResLargeur.value.trim();
        const resH = inputResHauteur.value.trim();
        if (!resW || !resH || parseInt(resW) < 1 || parseInt(resH) < 1) {
            info.style.color = "#cc0000";
            info.innerText = "Veuillez entrer des dimensions valides pour la résolution personnalisée (largeur et hauteur).";
            return;
        }
        resolutionVideo = `personnalisé (${parseInt(resW)}x${parseInt(resH)})`;
    }

    if (!frameDiviseur || parseInt(frameDiviseur) < 1) {
        info.style.color = "#cc0000";
        info.innerText = "Veuillez entrer un diviseur valide pour l'échantillonnage des images (ex. 5 pour 1/5).";
        return;
    }
    const frameSampling = `1/${parseInt(frameDiviseur)}`;

    let standardRail = selectStandard.value;
    if (standardRail === 'Personnalisé') {
        const largeurMm = inputCustomRail.value.trim();
        if (!largeurMm) {
            info.style.color = "#cc0000";
            info.innerText = "Veuillez entrer un écartement personnalisé en mm.";
            return;
        }
        standardRail = `${largeurMm} mm (Personnalisé)`;
    }

    if (modeGabarit === 'Profil CSV' && !fichierGabaritCsv) {
        info.style.color = "#cc0000";
        info.innerText = "Veuillez importer un fichier CSV de demi-profil pour le gabarit personnalisé.";
        return;
    }

    const formData = new FormData();
    formData.append('video', fichierPret);
    formData.append('nom', nomChoisiFinal);
    formData.append('dossier_output', dossierParentOutput);
    formData.append('nom_dossier_output', nomDossierOutput);
    formData.append('pays', iso3Actuel);
    formData.append('pays_nom', paysActuel);
    formData.append('standard_rail', standardRail);
    formData.append('resolution', resolutionVideo);
    formData.append('detection_mode', modeDetection);
    formData.append('yolo26_classes', JSON.stringify(yolo26ClassesChoisies));
    formData.append('yolo26_confiance_pct', yolo26ConfiancePct);
    formData.append('yoloe_mots', JSON.stringify(motsPersonnalises));
    formData.append('yoloe_confiance_pct', yoloeConfiancePct);
    formData.append('gabarit_mode', modeGabarit);
    formData.append('gabarit_largeur', facteurLargeur);
    formData.append('gabarit_hauteur', facteurHauteur);
    formData.append('frame_sampling', frameSampling);

    if (modeGabarit === 'Profil CSV' && fichierGabaritCsv) {
        formData.append('gabarit_csv', fichierGabaritCsv);
    }

    if (gpsFileInput && gpsFileInput.files && gpsFileInput.files.length > 0) {
        formData.append('gps_csv', gpsFileInput.files[0]);
    }

    for (const [id, fieldName] of Object.entries(CHECKBOX_MAP)) {
        const el = document.getElementById(id);
        formData.append(fieldName, el ? (el.checked ? "true" : "false") : "true");
    }

    info.style.color = "#0066cc";
    info.innerText = "Enregistrement de la vidéo et des paramètres...";

    fetch('/stocker', { method: 'POST', body: formData })
        .then(res => res.json())
        .then(data => {
            info.style.color = data.avertissement ? "#cc6600" : "#0066cc";
            info.innerText = data.avertissement ? data.statut + "\n" + data.avertissement : data.statut;
            actualiserAffichageFileAttente(data.videos_en_attente);

            if (data.dossier_output) {
                outputPathInput.value = data.dossier_output;
                outputBox.style.display = "block";
            }

            fichierPret = null;
            fileInput.value = "";
            if (gpsFileInput) gpsFileInput.value = "";
            inputNom.value = "";
            if (outputFolderNameInput) outputFolderNameInput.value = "";
            dropZone.innerHTML = SVG_ICONE_FICHIER;
        })
        .catch(err => {
            info.style.color = "#cc0000";
            info.innerText = "Erreur lors de l'enregistrement : " + err;
        });
}

function lancerAnalyse() {
    info.style.color = "#198754";
    info.innerText = "Lancement de l'analyse sur les vidéos en attente...";

    fetch('/analyser', { method: 'POST' })
        .then(res => res.json())
        .then(data => {
            if (data.erreur) {
                info.style.color = "#cc0000";
                info.innerText = data.erreur;
            } else {
                info.style.color = "#0066cc";
                info.innerText = data.statut;
                actualiserAffichageFileAttente([]);

                if (intervalleSuivi) clearInterval(intervalleSuivi);
                intervalleSuivi = setInterval(() => {
                    fetch('/statut')
                        .then(r => r.json())
                        .then(st => {
                            info.innerText = st.message;
                            if (st.dossier_output) {
                                outputPathInput.value = st.dossier_output;
                                outputBox.style.display = "block";
                            }
                            if (!st.en_cours) {
                                info.style.color = st.message.startsWith("Erreur") ? "#cc0000" : "#198754";
                                clearInterval(intervalleSuivi);
                            }
                        });
                }, 2000);
            }
        })
        .catch(err => {
            info.style.color = "#cc0000";
            info.innerText = "Erreur au lancement de l'analyse : " + err;
        });
}

function copierCheminOutput() {
    outputPathInput.select();
    navigator.clipboard.writeText(outputPathInput.value).then(() => {
        btnCopyOutput.innerText = "Copié !";
        setTimeout(() => {
            btnCopyOutput.innerText = "Copier";
        }, 1500);
    });
}
