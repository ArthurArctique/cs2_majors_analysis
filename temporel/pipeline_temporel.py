"""Des démos CS2 -> des données temporelles : un CSV par match, une ligne toutes les 5 secondes de round.

    python temporel/pipeline_temporel.py --destination dossier_des_csv

Sans autre précision, les démos viennent des trois jeux Kaggle du projet. On peut aussi donner un dossier, un zip ou un autre lien.
Mode d'emploi : README.md. Le plus simple est de passer par le notebook pipeline_temporel.ipynb.
"""
import argparse
import sys
from functools import partial
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent / 'commun'))

import polars as pl

import calculs
import calculs_temporel
import matchs

KAGGLE = ['https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3',       # le stage 3 de cinq Majors
          'https://www.kaggle.com/datasets/malekbennabi/projet-st11',              # leurs playoffs
          'https://www.kaggle.com/datasets/malekbennabi/cs2-exemple']              # une carte de Singapour
MAJOR = 'singapour_2026'          # celui de cs2-exemple : le nom de sa démo ne donne pas la ville
SORTIE = ICI / 'sortie'


def calculer(demo, match, major, numero_carte, pas):
    return calculs_temporel.table_temporelle(demo, match, major, numero_carte, pas)


def numeroter(d, fichier):
    """Un numéro par match, dans l'ordre des Majors, playoffs à la fin, et l'équipe 1 : celle qui commence côté T sur la première carte.
    La correspondance est gardée dans `fichier` : un match garde son numéro quand on en ajoute d'autres."""
    equipes = (d.filter(pl.col('seconde') == 0).sort('numero_carte', 'round')
                .select('match', 'major', equipe_1='equipe_T', equipe_2='equipe_CT').unique('match', keep='first')
                .with_columns(playoffs=pl.col('match').str.contains('playoffs'),
                              ordre=pl.col('major').replace_strict({m: i for i, m in enumerate(matchs.MAJORS.values())}))
                .sort('playoffs', 'ordre', 'match').drop('playoffs', 'ordre'))
    anciens = pl.read_csv(fichier).select('numero', 'match') if fichier.exists() else pl.DataFrame(schema={'numero': pl.Int64, 'match': pl.String})
    deja = anciens['numero'].max() or 0
    nouveaux = equipes.join(anciens, on='match', how='anti').select('match').with_row_index('numero', offset=deja + 1)
    numeros = pl.concat([anciens, nouveaux.select(pl.col('numero').cast(pl.Int64), 'match')]).join(equipes, on='match').sort('numero')
    numeros.write_csv(fichier)
    return numeros


def anonymiser(d, numeros):
    """Remplace le nom du match par son numéro, et les équipes par equipe_1 et equipe_2. Retire les noms des AWPers."""
    nom_1 = numeros.select('match', 'numero', calculs.nom_simple('equipe_1').alias('nom_1'))
    qui = lambda c: pl.when(calculs.nom_simple(c) == pl.col('nom_1')).then(pl.lit('equipe_1')).otherwise(pl.lit('equipe_2')).alias(c)
    return (d.drop('awper_T', 'awper_CT').join(nom_1, on='match')
             .with_columns(qui('equipe_T'), qui('equipe_CT'), match=pl.format('match_{}', pl.col('numero').cast(pl.String).str.zfill(3)))
             .drop('numero', 'nom_1').sort('match', 'numero_carte', 'carte', 'round', 'seconde'))


def lancer(source=None, major=None, test=(), pas=5, destination=None, processus=3, sortie=SORTIE):
    """Toute la pipeline : écrit un CSV par match dans `destination`, plus un Parquet de tous les matchs, et renvoie cette table."""
    if source is None:
        source, major = KAGGLE, major or MAJOR
    sortie = Path(sortie).expanduser() / f'{pas}s'                        # un dossier par pas : les tables ne se mélangent pas
    destination = Path(destination).expanduser() if destination else sortie / 'csv'
    try:
        destination.mkdir(parents=True, exist_ok=True)                    # dès maintenant : un disque débranché se voit avant les calculs
    except OSError as e:
        sys.exit(f"Impossible d'écrire dans {destination} : {e}")
    test = [test] if isinstance(test, str) else list(test)

    fichiers, rapport = matchs.traiter(source, major, sortie, partial(calculer, pas=pas), processus, '.parquet')
    d = calculs_temporel.assembler(fichiers, test)
    d = anonymiser(d, numeroter(d, sortie / 'correspondance.csv'))
    for (match,), t in d.group_by('match', maintain_order=True):
        t.write_csv(destination / f'{match}.csv')
    d.write_parquet(destination / 'tous_les_matchs.parquet')

    rounds = d.n_unique(['match', 'numero_carte', 'carte', 'round'])
    print(f"\n{d['match'].n_unique()} match(s), {d.n_unique(['match', 'numero_carte', 'carte'])} carte(s), {rounds} rounds, "
          f'{d.height} lignes, une toutes les {pas} secondes, dans {matchs.court(destination)}')
    if test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} match(s)")
    matchs.resumer(rapport, sortie)
    if rounds < rapport['rounds'].sum():
        print(f"{rapport['rounds'].sum() - rounds} rounds en double retirés : la même démo est dans deux archives")
    return d


def main():
    o = argparse.ArgumentParser(description='Des démos CS2 -> un CSV par match, une ligne toutes les 5 secondes de round.')
    o.add_argument('source', nargs='*', help='dossier des démos, zip, ou lien Kaggle (les trois jeux du projet par défaut)')
    o.add_argument('--major', help='Major des démos dont aucun nom ne donne la ville')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--pas', type=int, default=5, help='secondes entre deux lignes (5 par défaut)')
    o.add_argument('--destination', help='dossier où écrire les CSV, par exemple sur un disque externe')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', default=SORTIE, help='dossier des fichiers de travail (temporel/sortie par défaut)')
    o = o.parse_args()
    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    lancer(o.source or None, o.major, o.test, o.pas, o.destination, o.processus, o.sortie)


if __name__ == '__main__':
    main()
