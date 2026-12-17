"""Des démos CS2 -> un CSV et un Parquet, une ligne par round.

    python un_round_une_ligne/pipeline_rounds.py --destination dossier_des_csv

Sans autre précision, les démos viennent des trois jeux Kaggle du projet. On peut aussi donner un dossier, un zip ou un autre lien.
Mode d'emploi : README.md. Le plus simple est de passer par le notebook pipeline_rounds.ipynb.
"""
import argparse
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent / 'commun'))

import polars as pl

import calculs_rounds
import matchs

KAGGLE = ['https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3',       # le stage 3 de cinq Majors
          'https://www.kaggle.com/datasets/malekbennabi/projet-st11',              # leurs playoffs
          'https://www.kaggle.com/datasets/malekbennabi/cs2-exemple']              # une carte de Singapour
MAJOR = 'singapour_2026'          # celui de cs2-exemple : le nom de sa démo ne donne pas la ville
SORTIE = ICI / 'sortie'


def calculer(demo, match, major, numero_carte):
    return calculs_rounds.table_rounds(demo, match, major)


def lancer(source=None, major=None, test=(), destination=None, processus=3, sortie=SORTIE):
    """Toute la pipeline : écrit tous_les_rounds.csv et tous_les_rounds.parquet dans `destination`, et renvoie la table."""
    if source is None:
        source, major = KAGGLE, major or MAJOR
    sortie = Path(sortie).expanduser()
    destination = Path(destination).expanduser() if destination else sortie
    try:
        destination.mkdir(parents=True, exist_ok=True)                    # dès maintenant : un disque débranché se voit avant les calculs
    except OSError as e:
        sys.exit(f"Impossible d'écrire dans {destination} : {e}")
    test = [test] if isinstance(test, str) else list(test)

    fichiers, rapport = matchs.traiter(source, major, sortie, calculer, processus, '.csv')
    d = calculs_rounds.assembler(fichiers, test)
    d.write_csv(destination / 'tous_les_rounds.csv')
    d.write_parquet(destination / 'tous_les_rounds.parquet')

    print(f"\n{d.height} rounds, {d.n_unique(['match', 'carte'])} carte(s), {d['match'].n_unique()} match(s) "
          f"-> {matchs.court(destination)}/tous_les_rounds.csv et .parquet")
    if test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} match(s)")
    matchs.resumer(rapport, sortie)
    if d.height < rapport['rounds'].sum():
        print(f"{rapport['rounds'].sum() - d.height} rounds en double retirés : la même démo est dans deux archives")
    return d


def main():
    o = argparse.ArgumentParser(description='Des démos CS2 -> un CSV et un Parquet, une ligne par round.')
    o.add_argument('source', nargs='*', help='dossier des démos, zip, ou lien Kaggle (les trois jeux du projet par défaut)')
    o.add_argument('--major', help='Major des démos dont aucun nom ne donne la ville')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--destination', help='dossier où écrire le CSV et le Parquet, par exemple sur un disque externe')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', default=SORTIE, help='dossier des fichiers de travail (un_round_une_ligne/sortie par défaut)')
    o = o.parse_args()
    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    lancer(o.source or None, o.major, o.test, o.destination, o.processus, o.sortie)


if __name__ == '__main__':
    main()
