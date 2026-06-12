#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stereo_gui.py — Interface graphique pour stereo_planches.py

Sélection des dossiers d'entrée/sortie par fenêtres de choix, réglage des
options, journal de traitement en direct. Le traitement réutilise les
fonctions de stereo_planches.py.

Lancement :  python stereo_gui.py
Dépendances : tkinter (inclus avec Python), opencv-python, numpy, pillow
"""

import queue
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace

import stereo_planches as sp

# --- Paternité du programme (modifiable) ---
AUTEUR = "Grégory Mignot"
GITHUB = "https://github.com/Gregory-Mignot"

ICONE_ICO = "icone.ico"
ICONE_PNG = "icone.png"


class RedirecteurStdout:
    """Capture les print() du traitement vers une file thread-safe."""

    def __init__(self, file_msg: queue.Queue):
        self.file = file_msg

    def write(self, texte):
        if texte:
            self.file.put(texte)

    def flush(self):
        pass


class Application(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Stéréoscopie — séparation, anaglyphe, wobble")
        self.geometry("680x640")
        self.minsize(620, 560)

        self._appliquer_icone()

        self.file_msg = queue.Queue()
        self.thread = None

        self._construire_interface()
        self.after(100, self._vider_file_msg)

    # ------------------------------------------------------------------
    # Icône de fenêtre / barre des tâches
    # ------------------------------------------------------------------
    def _dossier_ressources(self):
        # En .exe PyInstaller (--onefile), les fichiers embarqués sont
        # décompressés dans sys._MEIPASS ; en .py, à côté du script.
        base = getattr(sys, "_MEIPASS", None)
        return Path(base) if base else Path(__file__).resolve().parent

    def _appliquer_icone(self):
        dossier = self._dossier_ressources()
        ico = dossier / ICONE_ICO
        png = dossier / ICONE_PNG
        try:
            if ico.exists():
                self.iconbitmap(default=str(ico))      # Windows
        except Exception:
            pass
        try:
            if png.exists():
                self._photo_icone = tk.PhotoImage(file=str(png))
                self.iconphoto(True, self._photo_icone)  # Linux/macOS
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Construction de l'UI
    # ------------------------------------------------------------------
    def _construire_interface(self):
        pad = {"padx": 8, "pady": 4}

        # --- Dossiers ---
        cadre_dossiers = ttk.LabelFrame(self, text="Dossiers")
        cadre_dossiers.pack(fill="x", padx=10, pady=(10, 4))

        self.var_entree = tk.StringVar()
        self.var_sortie = tk.StringVar(value="sorties_stereo")

        ttk.Label(cadre_dossiers, text="Entrée :").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(cadre_dossiers, textvariable=self.var_entree, width=52).grid(
            row=0, column=1, **pad)
        ttk.Button(cadre_dossiers, text="Parcourir…",
                   command=self._choisir_entree).grid(row=0, column=2, **pad)

        ttk.Label(cadre_dossiers, text="Sortie :").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(cadre_dossiers, textvariable=self.var_sortie, width=52).grid(
            row=1, column=1, **pad)
        ttk.Button(cadre_dossiers, text="Parcourir…",
                   command=self._choisir_sortie).grid(row=1, column=2, **pad)

        self.var_deplacer = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            cadre_dossiers,
            text="Déplacer les images d'origine dans leur dossier après traitement",
            variable=self.var_deplacer).grid(
            row=2, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 6))

        # --- Options ---
        cadre_opt = ttk.LabelFrame(self, text="Options")
        cadre_opt.pack(fill="x", padx=10, pady=4)

        # Anaglyphe
        ttk.Label(cadre_opt, text="Anaglyphe :").grid(row=0, column=0, sticky="w", **pad)
        self.var_anaglyphe = tk.StringVar(value="dubois")
        ttk.Combobox(cadre_opt, textvariable=self.var_anaglyphe, width=14,
                     state="readonly",
                     values=["dubois", "rouge-cyan", "rouge-bleu", "rouge-vert"]
                     ).grid(row=0, column=1, sticky="w", **pad)

        # Durée GIF
        ttk.Label(cadre_opt, text="Délai wobble (ms) :").grid(
            row=0, column=2, sticky="w", **pad)
        self.var_duree = tk.StringVar(value="150")
        ttk.Spinbox(cadre_opt, textvariable=self.var_duree, from_=40, to=1000,
                    increment=10, width=8).grid(row=0, column=3, sticky="w", **pad)

        # Décalage wobble
        ttk.Label(cadre_opt, text="Décalage wobble :").grid(
            row=1, column=0, sticky="w", **pad)
        self.var_decalage = tk.StringVar(value="auto")
        ttk.Entry(cadre_opt, textvariable=self.var_decalage, width=16).grid(
            row=1, column=1, sticky="w", **pad)

        # Décalage anaglyphe (plan de convergence)
        ttk.Label(cadre_opt, text="Décalage anaglyphe :").grid(
            row=4, column=0, sticky="w", **pad)
        self.var_ana_decalage = tk.StringVar(value="0")
        ttk.Entry(cadre_opt, textvariable=self.var_ana_decalage, width=16).grid(
            row=4, column=1, sticky="w", **pad)

        # Marge
        ttk.Label(cadre_opt, text="Marge bords (%) :").grid(
            row=1, column=2, sticky="w", **pad)
        self.var_marge = tk.StringVar(value="2")
        ttk.Spinbox(cadre_opt, textvariable=self.var_marge, from_=0, to=20,
                    increment=0.5, width=8).grid(row=1, column=3, sticky="w", **pad)

        # Seuil noir
        ttk.Label(cadre_opt, text="Seuil noir (vide=auto) :").grid(
            row=2, column=0, sticky="w", **pad)
        self.var_seuil = tk.StringVar(value="")
        ttk.Entry(cadre_opt, textvariable=self.var_seuil, width=16).grid(
            row=2, column=1, sticky="w", **pad)

        # Coupe manuelle
        ttk.Label(cadre_opt, text="Coupe X (vide=auto) :").grid(
            row=2, column=2, sticky="w", **pad)
        self.var_splitx = tk.StringVar(value="")
        ttk.Entry(cadre_opt, textvariable=self.var_splitx, width=10).grid(
            row=2, column=3, sticky="w", **pad)

        # Cases à cocher
        cadre_cases = ttk.Frame(cadre_opt)
        cadre_cases.grid(row=3, column=0, columnspan=4, sticky="w", padx=4, pady=(6, 4))
        self.var_inverser = tk.BooleanVar(value=False)
        self.var_pas_aligner = tk.BooleanVar(value=False)
        self.var_pas_recadrer = tk.BooleanVar(value=False)
        ttk.Checkbutton(cadre_cases, text="Inverser G/D",
                        variable=self.var_inverser).grid(row=0, column=0, sticky="w", padx=6)
        ttk.Checkbutton(cadre_cases, text="Pas d'alignement",
                        variable=self.var_pas_aligner).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Checkbutton(cadre_cases, text="Pas de recadrage",
                        variable=self.var_pas_recadrer).grid(row=0, column=2, sticky="w", padx=6)

        # --- Bouton lancer + barre ---
        cadre_action = ttk.Frame(self)
        cadre_action.pack(fill="x", padx=10, pady=6)
        self.bouton = ttk.Button(cadre_action, text="Lancer le traitement",
                                 command=self._lancer)
        self.bouton.pack(side="left")
        self.progression = ttk.Progressbar(cadre_action, mode="determinate")
        self.progression.pack(side="left", fill="x", expand=True, padx=(10, 0))

        # --- Journal ---
        cadre_log = ttk.LabelFrame(self, text="Journal")
        cadre_log.pack(fill="both", expand=True, padx=10, pady=4)
        self.journal = tk.Text(cadre_log, height=12, wrap="word", state="disabled",
                               bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 9))
        barre = ttk.Scrollbar(cadre_log, command=self.journal.yview)
        self.journal.configure(yscrollcommand=barre.set)
        self.journal.pack(side="left", fill="both", expand=True)
        barre.pack(side="right", fill="y")

        # --- Pied : paternité en bas à droite ---
        pied = ttk.Frame(self)
        pied.pack(fill="x", padx=10, pady=(0, 6))

        lien = tk.Label(pied, text="Gregory-Mignot", fg="#3a86d4",
                        cursor="hand2", font=("Segoe UI", 8, "underline"))
        lien.pack(side="right")
        lien.bind("<Button-1>", lambda e: webbrowser.open(GITHUB))

        ttk.Label(pied, text=f"{AUTEUR} · ", foreground="#888",
                  font=("Segoe UI", 8)).pack(side="right")

    # ------------------------------------------------------------------
    # Sélecteurs de dossiers
    # ------------------------------------------------------------------
    def _choisir_entree(self):
        chemin = filedialog.askdirectory(title="Dossier d'entrée (scans)")
        if chemin:
            self.var_entree.set(chemin)

    def _choisir_sortie(self):
        chemin = filedialog.askdirectory(title="Dossier de sortie")
        if chemin:
            self.var_sortie.set(chemin)

    # ------------------------------------------------------------------
    # Lancement du traitement (thread séparé)
    # ------------------------------------------------------------------
    def _lancer(self):
        if self.thread and self.thread.is_alive():
            return

        entree = self.var_entree.get().strip()
        sortie = self.var_sortie.get().strip()
        if not entree:
            messagebox.showwarning("Entrée manquante",
                                   "Choisissez un dossier (ou fichier) d'entrée.")
            return
        if not sortie:
            messagebox.showwarning("Sortie manquante",
                                   "Choisissez un dossier de sortie.")
            return

        # Construction de l'objet 'args' attendu par stereo_planches
        try:
            args = self._construire_args()
        except ValueError as e:
            messagebox.showerror("Option invalide", str(e))
            return

        self._ecrire_journal("", effacer=True)
        self.bouton.config(state="disabled")
        self.thread = threading.Thread(
            target=self._traiter_lot, args=(Path(entree), Path(sortie), args),
            daemon=True)
        self.thread.start()

    def _construire_args(self) -> SimpleNamespace:
        def entier_ou_none(valeur, nom):
            valeur = valeur.strip()
            if not valeur:
                return None
            try:
                return int(valeur)
            except ValueError:
                raise ValueError(f"{nom} doit être un entier (ou vide).")

        try:
            marge = float(self.var_marge.get())
        except ValueError:
            raise ValueError("La marge doit être un nombre.")
        try:
            duree = int(self.var_duree.get())
        except ValueError:
            raise ValueError("Le délai wobble doit être un entier.")

        return SimpleNamespace(
            split_x=entier_ou_none(self.var_splitx.get(), "Coupe X"),
            marge=marge,
            anaglyphe=self.var_anaglyphe.get(),
            anaglyphe_decalage=self.var_ana_decalage.get().strip() or "0",
            duree=duree,
            wobble_decalage=self.var_decalage.get().strip() or "auto",
            inverser=self.var_inverser.get(),
            pas_aligner=self.var_pas_aligner.get(),
            pas_recadrer=self.var_pas_recadrer.get(),
            seuil_noir=entier_ou_none(self.var_seuil.get(), "Seuil noir"),
            deplacer=self.var_deplacer.get(),
        )

    def _traiter_lot(self, entree: Path, sortie: Path, args):
        redir = RedirecteurStdout(self.file_msg)
        ancien_stdout = sys.stdout
        sys.stdout = redir
        try:
            sortie.mkdir(parents=True, exist_ok=True)
            if entree.is_dir():
                fichiers = sorted(f for f in entree.iterdir()
                                  if f.suffix.lower() in sp.EXTENSIONS)
            else:
                fichiers = [entree]

            if not fichiers:
                print(f"Aucune image trouvée dans {entree}")
                return

            print(f"{len(fichiers)} fichier(s) à traiter -> {sortie}/")
            self.file_msg.put(("__total__", len(fichiers)))

            for i, f in enumerate(fichiers, 1):
                try:
                    sp.traiter(f, sortie, args)
                except Exception as e:
                    print(f"  [erreur] {f.name} : {e}")
                self.file_msg.put(("__progres__", i))

            print("\nTerminé.")
        finally:
            sys.stdout = ancien_stdout
            self.file_msg.put(("__fin__", None))

    # ------------------------------------------------------------------
    # Pompe de messages -> journal (thread principal)
    # ------------------------------------------------------------------
    def _vider_file_msg(self):
        try:
            while True:
                msg = self.file_msg.get_nowait()
                if isinstance(msg, tuple):
                    code, valeur = msg
                    if code == "__total__":
                        self.progression.config(maximum=valeur, value=0)
                    elif code == "__progres__":
                        self.progression.config(value=valeur)
                    elif code == "__fin__":
                        self.bouton.config(state="normal")
                else:
                    self._ecrire_journal(msg)
        except queue.Empty:
            pass
        self.after(100, self._vider_file_msg)

    def _ecrire_journal(self, texte, effacer=False):
        self.journal.config(state="normal")
        if effacer:
            self.journal.delete("1.0", "end")
        if texte:
            self.journal.insert("end", texte)
            self.journal.see("end")
        self.journal.config(state="disabled")


if __name__ == "__main__":
    Application().mainloop()
