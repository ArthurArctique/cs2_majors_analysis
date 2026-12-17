"""Des démos CS2 -> un seul CSV, une ligne par round.

    python un_round_une_ligne/pipeline_rounds.py demos

`demos` : le dossier des démos, un zip, ou un lien Kaggle. Mode d'emploi : README.md.
Le plus simple est de passer par le notebook pipeline_rounds.ipynb.
"""
import argparse
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent / 'commun'))

import polars as pl

import calculs_rounds
import matchs

SORTIE = ICI / 'sortie'


def calculer(demo, match, major, numero_carte):
    return calculs_rounds.table_rounds(demo, match, major)


def lancer(source, major=None, test=(), processus=3, sortie=SORTIE):
    """Toute la pipeline : écrit les CSV dans le dossier `sortie` et renvoie la table de tous les rounds."""
    sortie = Path(sortie).expanduser()
    test = [test] if isinstance(test, str) else list(test)
    fichiers, rapport = matchs.traiter(source, major, sortie, calculer, processus, '.csv')
    d = calculs_rounds.assembler(fichiers, test)
    d.write_csv(sortie / 'tous_les_rounds.csv')

    print(f"\n{matchs.court(sortie)}/tous_les_rounds.csv : {d.height} rounds, {d.n_unique(['match', 'carte'])} carte(s), {d['match'].n_unique()} match(s)")
    if test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} match(s)")
    matchs.resumer(rapport, sortie)
    if d.height < rapport['rounds'].sum():
        print(f"{rapport['rounds'].sum() - d.height} rounds en double retirés : la même démo est dans deux archives")
    return d


def main():
    o = argparse.ArgumentParser(description='Des démos CS2 -> un seul CSV, une ligne par round.')
    o.add_argument('source', nargs='+', help='dossier des démos, zip, ou lien Kaggle')
    o.add_argument('--major', help='Major des démos dont aucun nom ne donne la ville')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', default=SORTIE, help='dossier des résultats (un_round_une_ligne/sortie par défaut)')
    o = o.parse_args()
    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    lancer(o.source, o.major, o.test, o.processus, o.sortie)


if __name__ == '__main__':
    main()
