"""Des démos CS2 -> table temporelle, une ligne par seconde de round.

    python pipeline_temporel.py demos

`demos` : un zip, ou le dossier où il est. Dans le zip, une archive par match ; dans chaque archive, un .dem par carte.
Sorties dans `sortie_temporel/` :
- `toutes_les_secondes.parquet` (complet, idéal pour PyTorch / GRU)
- `toutes_les_secondes.csv` (si --sans-csv n'est pas activé)
- `toutes_les_secondes_10s.csv` (1 ligne toutes les 10 s quand --pas 1, pour comparer dans R)
"""
import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import active_children, get_context
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile

import polars as pl

import calculs
import calculs_temporel
from pipeline import MAJORS, controler, echec, lister_matchs, sortir_demos

SORTIE = Path(__file__).resolve().parent / 'sortie_temporel'
RAPPORT = {
    'match': pl.String, 'demo': pl.String, 'carte': pl.String,
    'rounds': pl.Int64, 'secondes': pl.Int64, 'score': pl.String, 'etat': pl.String, 'fichiers': pl.String,
}


# ---------- Un match ----------
def traiter_match(travail, dossier, pas=1):
    """Extrait les démos d'un match et calcule la table temporelle par carte. Une démo illisible n'arrête pas les autres."""
    match, cartes = travail['match'], {}
    for source, fichiers in travail['sources']:
        for d in sortir_demos(source, fichiers, Path(mkdtemp(dir=dossier))):
            cartes.setdefault(re.sub(r'-p\d+$', '', str(d.with_suffix(''))), []).append(d)
    if not cartes:
        raise ValueError('aucun .dem dans cette archive')

    tables, lignes = [], []
    for parties in cartes.values():
        ligne = {'match': match, 'demo': ' + '.join(d.name for d in parties)}
        try:
            t = calculs_temporel.table_secondes(calculs_temporel.ouvrir(parties), match, travail['major'], pas=pas)
            score, etat = controler(t.unique('round', maintain_order=True))
            ligne |= {
                'carte': t['carte'][0],
                'rounds': t['round'].n_unique(),
                'secondes': t.height,
                'score': score,
                'etat': etat,
            }
            tables.append(t)
        except KeyboardInterrupt:
            raise
        except BaseException as e:
            ligne['etat'] = echec(e, dossier)
        lignes.append(ligne)

    paires = [' - '.join(sorted({t['equipe_T'][0], t['equipe_CT'][0]})) for t in tables]
    if len(set(paires)) > 1:
        tables = [t.with_columns(match=pl.col('match') + f' ({p})') for t, p in zip(tables, paires)]
    return tables, lignes


def isoler(travail, pas=1):
    """Un processus neuf par match : s'il plante, les autres continuent. Les démos extraites sont effacées à la fin."""
    with TemporaryDirectory() as dossier, ProcessPoolExecutor(1, mp_context=get_context('spawn')) as processus:
        try:
            return processus.submit(traiter_match, travail, dossier, pas).result()
        except Exception as e:
            return [], [{'match': travail['match'], 'demo': travail['fichiers'], 'etat': echec(e, dossier)}]


# ---------- Tout le zip ----------
def parquet_du_match(sortie, match):
    return sortie / 'par_match' / (re.sub(r'[^\w.-]+', '_', match.replace('/', '__')) + '.parquet')


def traiter_tout(travail, sortie, pas, processus):
    """Traite les matchs en parallèle. Chaque match fini est écrit en Parquet : on peut arrêter et reprendre."""
    fichier = sortie / 'rapport.csv'
    rapport = pl.read_csv(fichier, schema=RAPPORT) if fichier.exists() else pl.DataFrame(schema=RAPPORT)
    echecs = set(rapport.filter(pl.col('etat').str.starts_with('échec'))['match'])
    finis = {
        x for x in rapport.select('match', 'fichiers').iter_rows()
        if x[0] not in echecs and parquet_du_match(sortie, x[0]).exists()
    }
    a_faire = [t for t in travail if (t['match'], t['fichiers']) not in finis]
    print(f'{len(travail)} match(s), dont {len(travail) - len(a_faire)} déjà traité(s)')

    debut = time.time()
    with ThreadPoolExecutor(processus) as fils:
        en_cours = {fils.submit(isoler, t, pas): t for t in a_faire}
        try:
            for i, f in enumerate(as_completed(en_cours), 1):
                match, (tables, lignes) = en_cours[f]['match'], f.result()
                lignes = [x | {'fichiers': en_cours[f]['fichiers']} for x in lignes]
                if tables:
                    cible = parquet_du_match(sortie, match)
                    cible.parent.mkdir(parents=True, exist_ok=True)
                    pl.concat(tables, how='vertical_relaxed').write_parquet(cible)
                rapport = pl.concat([rapport.filter(pl.col('match') != match), pl.DataFrame(lignes, schema=RAPPORT)]).sort('match', 'demo')
                rapport.write_csv(fichier)
                reste = (time.time() - debut) / i * (len(a_faire) - i) / 60
                n_rounds = sum(x.get('rounds') or 0 for x in lignes)
                n_sec = sum(x.get('secondes') or 0 for x in lignes)
                print(
                    f'[{i}/{len(a_faire)}] {match} : {len(tables)} carte(s), {n_rounds} rounds, {n_sec} s',
                    f'(reste {reste:.0f} min)' if i >= processus else '',
                )
                for x in lignes:
                    if x['etat'] != 'ok':
                        print(f"      {x['demo']} : {x['etat']}")
        except KeyboardInterrupt:
            fils.shutdown(wait=False, cancel_futures=True)
            for p in active_children():
                p.terminate()
            sys.exit('Arrêté. Relancer reprendra où on en était.')
    return rapport


def lancer(source, major=None, test=(), pas=1, processus=3, sortie=SORTIE, csv=True):
    """Lance la pipeline temporelle : écrit Parquet (+ CSV optionnels) dans `sortie` et renvoie la table Polars."""
    source, sortie = Path(source).expanduser(), Path(sortie).expanduser().resolve()
    test = [test] if isinstance(test, str) else list(test)
    if pas <= 0:
        sys.exit('`pas` doit être strictement positif (ex. 1 pour 1 ligne par seconde).')
    if major and major not in MAJORS.values():
        sys.exit(f"Major inconnu : {major}. Choisir parmi {', '.join(MAJORS.values())}.")
    if not source.exists():
        sys.exit(f'{source} est introuvable. Donner le dossier où se trouve le zip de démos, ou le chemin du zip.')
    try:
        travail = lister_matchs(source.resolve(), major)
    except (ValueError, BadZipFile) as e:
        sys.exit(f'{source.name} : {e}')
    if not travail:
        sys.exit(f'Aucune démo ni archive dans {source}.')

    (sortie / 'par_match').mkdir(parents=True, exist_ok=True)
    calculs.NavMesh('de_dust2'), calculs.Callouts('de_dust2')
    rapport = traiter_tout(travail, sortie, pas, processus)

    fichiers = sorted((sortie / 'par_match').glob('*.parquet'))
    if not fichiers:
        sys.exit(f'Aucune seconde lue. Les raisons sont dans {sortie.name}/rapport.csv.')

    d = calculs_temporel.assembler_temporel(fichiers, test)
    p_parquet = sortie / 'toutes_les_secondes.parquet'
    d.write_parquet(p_parquet)

    fichiers_ecrits = [f'{p_parquet.name} ({p_parquet.stat().st_size / 1e6:.1f} Mo)']
    if csv:
        p_csv = sortie / 'toutes_les_secondes.csv'
        d.write_csv(p_csv)
        fichiers_ecrits.append(f'{p_csv.name} ({p_csv.stat().st_size / 1e6:.1f} Mo)')
        if pas == 1:
            p_10s = sortie / 'toutes_les_secondes_10s.csv'
            d.filter(pl.col('seconde') % 10 == 0).write_csv(p_10s)
            fichiers_ecrits.append(f'{p_10s.name} ({p_10s.stat().st_size / 1e6:.1f} Mo)')

    n_rounds = d.n_unique(['match', 'carte', 'round'])
    print(f"\n{sortie.name}/ : {d.height} lignes, {n_rounds} rounds, {d.n_unique(['match', 'carte'])} carte(s), {d['match'].n_unique()} match(s)")
    print('Fichiers :', ', '.join(fichiers_ecrits))
    if test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} match(s)")
    for etat in ('échec', 'à vérifier'):
        n = rapport['etat'].str.starts_with(etat).sum()
        if n:
            print(f'{n} démo(s) « {etat} » : voir {sortie.name}/rapport.csv')
    if d.height < rapport['secondes'].fill_null(0).sum():
        print(f"{rapport['secondes'].fill_null(0).sum() - d.height} lignes en double retirées : la même démo est dans deux archives")
    return d


def main():
    o = argparse.ArgumentParser(description='Des démos CS2 -> table temporelle (1 ligne par seconde).')
    o.add_argument('source', help='zip de démos, ou dossier')
    o.add_argument('--major', help='Major des démos dont le zip, le dossier ou l\'archive ne donne pas la ville')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--pas', type=int, default=1, help='pas temporel en secondes (1 par défaut)')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', default=SORTIE, help='dossier des résultats (sortie_temporel/ par défaut)')
    o.add_argument('--sans-csv', action='store_true', help='écrit uniquement le Parquet (plus rapide sur gros volume)')
    o = o.parse_args()
    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    lancer(o.source, o.major, o.test, o.pas, o.processus, o.sortie, csv=not o.sans_csv)


if __name__ == '__main__':
    main()
