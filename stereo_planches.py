#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stereo_planches.py — Traitement de planches stéréoscopiques scannées (plaques de verre)

Chaîne complète :
  1. Séparation automatique des vues gauche/droite (détection de la bande
     sombre centrale par profil de projection vertical, repli au milieu)
  2. Alignement automatique de la vue droite sur la vue gauche (ECC, repli ORB)
  3. Génération d'un anaglyphe (rouge/cyan Dubois, rouge/bleu ou rouge/vert)
  4. Génération d'un GIF "wiggle"

Usage :
  python stereo_planches.py scan.tif
  python stereo_planches.py dossier_scans/ -o resultats/
  python stereo_planches.py scan.tif --anaglyphe dubois --duree 120 --split-x 2450
  python stereo_planches.py scan.tif --pas-aligner          # désactive l'alignement
  python stereo_planches.py scan.tif --marge 3              # rogne 3% de bord par vue

Dépendances : opencv-python, numpy, pillow
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# ---------------------------------------------------------------------------
# 1. Séparation gauche / droite
# ---------------------------------------------------------------------------

def trouver_separation(img_gris: np.ndarray, fenetre: float = 0.30) -> int:
    """Cherche la colonne de séparation dans le tiers central du scan.

    Sur une plaque stéréo, la zone entre les deux vues (monture, verre nu)
    est généralement la bande verticale la plus sombre OU la plus uniforme
    du centre. On combine luminosité et variance verticale pour la trouver.
    Retourne l'abscisse de la colonne de coupe.
    """
    h, w = img_gris.shape
    x0 = int(w * (0.5 - fenetre / 2))
    x1 = int(w * (0.5 + fenetre / 2))
    zone = img_gris[:, x0:x1].astype(np.float32)

    profil_lum = zone.mean(axis=0)            # luminosité moyenne par colonne
    profil_var = zone.std(axis=0)             # contraste vertical par colonne

    # Normalisation 0-1 puis score : on cherche sombre ET peu contrasté
    def norm(v):
        v = v - v.min()
        m = v.max()
        return v / m if m > 0 else v

    score = norm(profil_lum) + norm(profil_var)

    # Lissage pour éviter les minima parasites (rayures, poussières)
    noyau = max(5, (x1 - x0) // 50) | 1
    score = np.convolve(score, np.ones(noyau) / noyau, mode="same")

    x_coupe = x0 + int(np.argmin(score))
    return x_coupe


def recadrer_noir(img: np.ndarray, seuil: int | None = None,
                  fraction: float = 0.05, nom: str = "") -> np.ndarray:
    """Rogne la bordure noire autour d'une photo, en rectangle.

    On binarise (pixels > seuil = contenu), puis on garde les lignes et
    colonnes où au moins `fraction` des pixels sont du contenu. Le rectangle
    englobant ces lignes/colonnes définit la découpe. Raisonner en proportion
    (et pas avec .any()) évite qu'une poussière claire ou une rayure ne
    bloque le recadrage.
    """
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    if seuil is None:
        # Seuil adaptatif : un quart de la luminosité moyenne, plancher à 15
        seuil = max(15, int(gris.mean() * 0.25))

    masque = gris > seuil
    frac_lignes = masque.mean(axis=1)
    frac_cols = masque.mean(axis=0)

    lignes = np.where(frac_lignes > fraction)[0]
    cols = np.where(frac_cols > fraction)[0]

    if lignes.size == 0 or cols.size == 0:
        print(f"  [recadrage{nom}] aucune zone de contenu détectée, vue inchangée")
        return img

    y0, y1 = lignes[0], lignes[-1] + 1
    x0, x1 = cols[0], cols[-1] + 1
    h, w = gris.shape
    print(f"  [recadrage{nom}] {w}x{h} -> {x1 - x0}x{y1 - y0} "
          f"(seuil noir = {seuil})")
    return img[y0:y1, x0:x1]


def separer_vues(img: np.ndarray, split_x: int | None, marge_pct: float):
    """Découpe le scan en deux vues, avec rognage optionnel des bords."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    if split_x is None:
        split_x = trouver_separation(gris)
        print(f"  [séparation] coupe auto détectée à x = {split_x}")
    else:
        print(f"  [séparation] coupe manuelle à x = {split_x}")

    gauche = img[:, :split_x]
    droite = img[:, split_x:]

    if marge_pct > 0:
        def rogner(v):
            h, w = v.shape[:2]
            mx, my = int(w * marge_pct / 100), int(h * marge_pct / 100)
            return v[my:h - my, mx:w - mx]
        gauche, droite = rogner(gauche), rogner(droite)
        print(f"  [séparation] rognage {marge_pct}% appliqué")

    # Harmonisation des dimensions (la coupe n'est jamais pile au milieu)
    h = min(gauche.shape[0], droite.shape[0])
    w = min(gauche.shape[1], droite.shape[1])
    return gauche[:h, :w], droite[:h, :w]

# ---------------------------------------------------------------------------
# 2. Alignement de la vue droite sur la vue gauche
# ---------------------------------------------------------------------------

def aligner(gauche: np.ndarray, droite: np.ndarray) -> np.ndarray:
    """Aligne 'droite' sur 'gauche' (rotation + translation verticale surtout).

    ECC euclidien sur version réduite (rapide même sur scans 100+ Mpx),
    repli sur appariement ORB si la convergence échoue.
    NB : on garde volontairement la disparité horizontale (c'est elle qui
    porte le relief) — le modèle euclidien estimé globalement corrige
    l'essentiel du décalage vertical et de la rotation sans l'écraser.
    """
    g1 = cv2.cvtColor(gauche, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(droite, cv2.COLOR_BGR2GRAY)

    # Réduction pour l'estimation
    echelle = min(1.0, 1200.0 / max(g1.shape))
    p1 = cv2.resize(g1, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(g2, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
    p1 = cv2.GaussianBlur(p1, (5, 5), 0)
    p2 = cv2.GaussianBlur(p2, (5, 5), 0)

    warp = np.eye(2, 3, dtype=np.float32)
    try:
        criteres = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, warp = cv2.findTransformECC(p1, p2, warp, cv2.MOTION_EUCLIDEAN, criteres)
        print("  [alignement] ECC convergé")
    except cv2.error:
        print("  [alignement] ECC échoué, repli sur ORB")
        orb = cv2.ORB_create(4000)
        k1, d1 = orb.detectAndCompute(p1, None)
        k2, d2 = orb.detectAndCompute(p2, None)
        if d1 is None or d2 is None:
            print("  [alignement] ORB échoué, vues utilisées telles quelles")
            return droite
        appariements = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
        appariements = sorted(appariements, key=lambda m: m.distance)[:200]
        if len(appariements) < 10:
            print("  [alignement] trop peu d'appariements, vues telles quelles")
            return droite
        pts1 = np.float32([k1[m.queryIdx].pt for m in appariements])
        pts2 = np.float32([k2[m.trainIdx].pt for m in appariements])
        m, _ = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
        if m is None:
            return droite
        warp = m.astype(np.float32)

    # Remise à l'échelle de la transformation (la translation est en pixels)
    warp[0, 2] /= echelle
    warp[1, 2] /= echelle

    h, w = gauche.shape[:2]
    droite_alignee = cv2.warpAffine(
        droite, warp, (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    dx, dy = warp[0, 2], warp[1, 2]
    angle = np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))
    print(f"  [alignement] correction : dx={dx:+.1f}px dy={dy:+.1f}px rot={angle:+.2f}°")
    return droite_alignee

# ---------------------------------------------------------------------------
# 3. Anaglyphes
# ---------------------------------------------------------------------------

# Matrices de Dubois (rouge/cyan optimisé) — entrées/sorties RGB [0..1]
DUBOIS_G = np.array([[ 0.456,  0.500,  0.176],
                     [-0.040, -0.038, -0.016],
                     [-0.015, -0.021, -0.005]])
DUBOIS_D = np.array([[-0.043, -0.088, -0.002],
                     [ 0.378,  0.734, -0.018],
                     [-0.072, -0.113,  1.226]])


def anaglyphe(gauche: np.ndarray, droite: np.ndarray, mode: str,
              decalage="0") -> np.ndarray:
    """Construit l'anaglyphe (entrées BGR OpenCV, sortie BGR).

    decalage : choix du plan de convergence (plan rendu à frange zéro).
      "0"    -> disparité brute (défaut, plan de convergence d'origine)
      "auto" -> recalage sur le plan dominant (franges minimales au fond)
      entier -> décalage horizontal manuel en px (déplace le plan net :
                ajustez pour amener le sujet à frange zéro)
    """
    # Décalage optionnel de la vue droite avant combinaison
    if decalage not in ("0", 0, "", None):
        if decalage == "auto":
            dx, dy = decalage_phase(gauche, droite)
            print(f"  [anaglyphe] plan recalé (auto) : dx={dx:+d}px dy={dy:+d}px")
        else:
            dx, dy = int(decalage), 0
            print(f"  [anaglyphe] décalage manuel : dx={dx:+d}px")
        if dx or dy:
            h, w = gauche.shape[:2]
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            droite = cv2.warpAffine(droite, M, (w, h),
                                    borderMode=cv2.BORDER_REPLICATE)
            mx, my = abs(dx), abs(dy)
            y1, x1 = (h - my if my else h), (w - mx if mx else w)
            gauche, droite = gauche[my:y1, mx:x1], droite[my:y1, mx:x1]

    g = cv2.cvtColor(gauche, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    d = cv2.cvtColor(droite, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if mode == "dubois":
        out = g @ DUBOIS_G.T + d @ DUBOIS_D.T
    else:
        gg = cv2.cvtColor(gauche, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        dg = cv2.cvtColor(droite, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        out = np.zeros_like(g)
        out[..., 0] = gg                       # canal rouge <- oeil gauche
        if mode == "rouge-cyan":
            out[..., 1] = dg
            out[..., 2] = dg
        elif mode == "rouge-bleu":
            out[..., 2] = dg
        elif mode == "rouge-vert":
            out[..., 1] = dg
        else:
            raise ValueError(f"mode anaglyphe inconnu : {mode}")

    out = np.clip(out, 0, 1)
    return cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------------------
# 4. GIF wiggle
# ---------------------------------------------------------------------------

def decalage_phase(gauche: np.ndarray, droite: np.ndarray) -> tuple[int, int]:
    """Décalage (dx, dy) entier qui recale 'droite' sur 'gauche'.

    Corrélation de phase : trouve la translation dominante entre les deux
    vues, c.-à-d. le plan de profondeur le plus étendu (souvent l'arrière-plan
    ou le sujet principal). On l'utilise comme pivot du wobble.
    """
    g = cv2.cvtColor(gauche, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.cvtColor(droite, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fenetre = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(g, d, fenetre)
    return int(round(dx)), int(round(dy))


def gif_wiggle(gauche: np.ndarray, droite: np.ndarray, chemin: Path,
               duree_ms: int, decalage="auto", largeur_max: int = 1000):
    """GIF alternant les deux vues, avec recalage du pivot.

    decalage :
      "auto" -> corrélation de phase, le wobble pivote autour du plan dominant
      "0"    -> aucun recalage, disparité brute (balancement maximal)
      entier -> décalage horizontal manuel en pixels (+ = vers la droite)
    Le recalage est appliqué pour moitié à chaque trame, afin que l'animation
    berce symétriquement autour du point fixe au lieu de sauter d'un côté.
    """
    h, w = gauche.shape[:2]

    # Détermination du décalage à compenser
    if decalage == "auto":
        dx, dy = decalage_phase(gauche, droite)
        print(f"  [wobble] décalage auto compensé : dx={dx:+d}px dy={dy:+d}px")
    else:
        dx, dy = int(decalage), 0
        if dx:
            print(f"  [wobble] décalage manuel compensé : dx={dx:+d}px")

    if dx or dy:
        # Moitié sur chaque vue, sens opposés -> pivot centré
        M_g = np.float32([[1, 0, -dx / 2], [0, 1, -dy / 2]])
        M_d = np.float32([[1, 0,  dx / 2], [0, 1,  dy / 2]])
        gauche = cv2.warpAffine(gauche, M_g, (w, h), borderMode=cv2.BORDER_REPLICATE)
        droite = cv2.warpAffine(droite, M_d, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # Rognage des bords introduits par le décalage
        mx, my = abs(dx) // 2 + 1, abs(dy) // 2 + 1
        gauche = gauche[my:h - my, mx:w - mx]
        droite = droite[my:h - my, mx:w - mx]
        h, w = gauche.shape[:2]

    if w > largeur_max:
        f = largeur_max / w
        taille = (largeur_max, int(h * f))
        gauche = cv2.resize(gauche, taille, interpolation=cv2.INTER_AREA)
        droite = cv2.resize(droite, taille, interpolation=cv2.INTER_AREA)

    img_g = Image.fromarray(cv2.cvtColor(gauche, cv2.COLOR_BGR2RGB))
    img_d = Image.fromarray(cv2.cvtColor(droite, cv2.COLOR_BGR2RGB))
    img_g.save(chemin, save_all=True, append_images=[img_d],
               duration=duree_ms, loop=0, optimize=True)

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def traiter(fichier: Path, dossier_sortie: Path, args):
    print(f"\n=== {fichier.name} ===")
    img = cv2.imread(str(fichier), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  [erreur] lecture impossible : {fichier}")
        return
    print(f"  [lecture] {img.shape[1]}x{img.shape[0]} px")

    gauche, droite = separer_vues(img, args.split_x, args.marge)

    if not args.pas_recadrer:
        gauche = recadrer_noir(gauche, args.seuil_noir, nom=" gauche")
        droite = recadrer_noir(droite, args.seuil_noir, nom=" droite")
        # Harmonisation des tailles après recadrage indépendant
        h = min(gauche.shape[0], droite.shape[0])
        w = min(gauche.shape[1], droite.shape[1])
        gauche, droite = gauche[:h, :w], droite[:h, :w]

    if args.inverser:
        gauche, droite = droite, gauche
        print("  [séparation] vues inversées (option --inverser)")

    if not args.pas_aligner:
        droite = aligner(gauche, droite)

    # Un sous-dossier par image, fichiers préfixés du nom d'origine
    dossier_image = dossier_sortie / fichier.stem
    dossier_image.mkdir(parents=True, exist_ok=True)
    base = dossier_image / fichier.stem
    print(f"  [sortie] dossier : {dossier_image.name}/")

    cv2.imwrite(f"{base}_gauche.png", gauche)
    cv2.imwrite(f"{base}_droite.png", droite)
    print(f"  [sortie] vues séparées : {fichier.stem}_gauche.png / _droite.png")

    ana = anaglyphe(gauche, droite, args.anaglyphe, args.anaglyphe_decalage)
    cv2.imwrite(f"{base}_anaglyphe.png", ana)
    print(f"  [sortie] anaglyphe ({args.anaglyphe}) : {fichier.stem}_anaglyphe.png")

    chemin_gif = Path(f"{base}_wobble.gif")
    gif_wiggle(gauche, droite, chemin_gif, args.duree, args.wobble_decalage)
    print(f"  [sortie] GIF wobble ({args.duree} ms/vue) : {fichier.stem}_wobble.gif")

    # Déplacement de l'original dans son dossier (vide le dossier d'entrée).
    # Fait en dernier : si une étape précédente a échoué, l'original reste
    # en place et le scan pourra être relancé.
    if args.deplacer:
        dest = dossier_image / fichier.name
        if dest.exists():
            print(f"  [déplacement] {dest.name} existe déjà, original laissé en place")
        else:
            shutil.move(str(fichier), str(dest))
            print(f"  [déplacement] original -> {dossier_image.name}/{fichier.name}")


def main():
    p = argparse.ArgumentParser(
        description="Séparation + anaglyphe + GIF wiggle pour planches stéréo scannées")
    p.add_argument("entree", help="fichier image ou dossier de scans")
    p.add_argument("-o", "--sortie", default="sorties_stereo",
                   help="dossier de sortie (défaut : sorties_stereo)")
    p.add_argument("--split-x", type=int, default=None,
                   help="abscisse de coupe manuelle (défaut : détection auto)")
    p.add_argument("--marge", type=float, default=2.0,
                   help="rognage des bords de chaque vue en %% (défaut : 2)")
    p.add_argument("--anaglyphe", default="dubois",
                   choices=["dubois", "rouge-cyan", "rouge-bleu", "rouge-vert"],
                   help="type d'anaglyphe (défaut : dubois, le plus confortable)")
    p.add_argument("--anaglyphe-decalage", default="0",
                   help="plan de convergence de l'anaglyphe : '0' (disparité "
                        "brute, défaut), 'auto' (franges minimales au fond), ou "
                        "un entier = décalage horizontal manuel en px (amène le "
                        "sujet à frange zéro)")
    p.add_argument("--duree", type=int, default=150,
                   help="délai de chaque vue dans le GIF wobble, en ms "
                        "(défaut : 150 ; 100-120 = plus nerveux, 200+ = plus lent)")
    p.add_argument("--wobble-decalage", default="auto",
                   help="recalage du wobble : 'auto' (pivot sur le plan "
                        "dominant, défaut), '0' (disparité brute, balancement "
                        "max), ou un entier = décalage horizontal manuel en px")
    p.add_argument("--inverser", action="store_true",
                   help="échange gauche/droite (si relief inversé/pseudoscopique)")
    p.add_argument("--pas-aligner", action="store_true",
                   help="désactive l'alignement automatique")
    p.add_argument("--pas-recadrer", action="store_true",
                   help="désactive le recadrage de la bordure noire")
    p.add_argument("--seuil-noir", type=int, default=None,
                   help="seuil de noir 0-255 pour le recadrage "
                        "(défaut : adaptatif)")
    p.add_argument("--deplacer", action="store_true",
                   help="déplace chaque scan original dans son dossier de "
                        "traitement (vide le dossier d'entrée au fur et à mesure)")
    args = p.parse_args()

    entree = Path(args.entree)
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    if entree.is_dir():
        fichiers = sorted(f for f in entree.iterdir()
                          if f.suffix.lower() in EXTENSIONS)
        if not fichiers:
            sys.exit(f"Aucune image trouvée dans {entree}")
    else:
        fichiers = [entree]

    print(f"{len(fichiers)} fichier(s) à traiter -> {sortie}/")
    for f in fichiers:
        traiter(f, sortie, args)
    print("\nTerminé.")


if __name__ == "__main__":
    main()
