"""Un zip de démos CS2 -> un seul CSV, une ligne par round.

    python pipeline/pipeline.py demos.zip --major singapour_2026

Le zip contient une archive par match, avec un .dem par carte. Mode d'emploi : pipeline/README.md.
Ce fichier s'occupe des archives et du déroulement ; le calcul des colonnes est dans calculs.py.
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, is_zipfile

import polars as pl

import calculs

# ville cherchée dans les noms de dossiers et de fichiers -> nom du Major dans donnees_externes/top10_valve.csv
MAJORS = {'copenhag': 'copenhague_2024', 'shanghai': 'shanghai_2024', 'austin': 'austin_2025',
          'budapest': 'budapest_2025', 'cologne': 'cologne_2026', 'singap': 'singapour_2026'}
CARTES = 'ancient|anubis|cache|dust2|inferno|mirage|nuke|overpass|train|vertigo'
ARCHIVES = ('.zip', '.rar', '.7z')
RAPPORT = {'match': pl.String, 'demo': pl.String, 'carte': pl.String, 'rounds': pl.Int64, 'score': pl.String, 'etat': pl.String}


# ---------- Archives ----------
def tar(*options):
    """Lit les .rar et .7z avec bsdtar, qui est le `tar` de macOS et de Windows."""
    r = subprocess.run([shutil.which('bsdtar') or 'tar', *map(str, options)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f'archive illisible : {r.stderr.strip()[-150:]}')
    return r.stdout.splitlines()


def lister(source):
    """Les .dem et les archives contenus dans un dossier ou une archive, sans les fichiers cachés que macOS ajoute."""
    if source.is_dir():
        noms = [f.relative_to(source).as_posix() for f in source.rglob('*')]
    elif is_zipfile(source):
        with ZipFile(source) as z:
            noms = z.namelist()
    else:
        noms = tar('-tf', source)
    return sorted(n for n in noms if n.lower().endswith(('.dem', *ARCHIVES)) and not re.search(r'(^|/)(__MACOSX/|\._)', n))


def extraire(source, noms, dossier):
    """Sort ces fichiers de l'archive. Dans un dossier, ils sont lus sur place."""
    if source.is_dir():
        return [source / n for n in noms]
    if is_zipfile(source):
        with ZipFile(source) as z:
            return [Path(z.extract(n, dossier)) for n in noms]
    tar('-xf', source, '-C', dossier, *noms)
    return [dossier / n for n in noms]


def sortir_demos(source, noms, dossier):
    """Les .dem de ces fichiers ; une archive est ouverte à son tour."""
    demos = []
    for f in extraire(source, noms, dossier):
        demos += [f] if f.suffix.lower() == '.dem' else sortir_demos(f, lister(f), Path(mkdtemp(dir=dossier)))
    return demos


def lister_matchs(source, major=None):
    """Un match = une archive à l'intérieur du zip, ou les .dem en vrac qui ont le même nom avant « -m3-dust2 »."""
    matchs = {}
    for n in lister(source):
        nom = str(PurePosixPath(n).with_suffix(''))
        if n.lower().endswith('.dem'):
            nom = re.sub(rf'(-m\d+)?-({CARTES})(-p\d+)?$', '', nom)
        matchs.setdefault(nom, []).append(n)

    travail = []
    for nom, fichiers in matchs.items():
        chemin = f'{source.name}/{nom}'.lower()
        villes = sorted((chemin.rfind(v), v) for v in MAJORS if v in chemin)          # la plus à droite : la plus précise
        m = major or (MAJORS[villes[-1][1]] if villes else None)
        if not m:
            sys.exit(f"Quel Major pour « {nom} » ? Relancer avec --major ({', '.join(MAJORS.values())}).")
        travail.append({'match': f'{m}/{source.stem}/{nom}', 'major': m, 'source': source, 'fichiers': fichiers})
    return travail


# ---------- Un match ----------
def controler(t):
    """Le score, et « ok » si c'est celui d'une carte terminée : 13 rounds gagnés, ou 16, 19, 22... en prolongation."""
    gagnants = t.select(g=pl.when(pl.col('vainqueur') == 'T').then('equipe_T').otherwise('equipe_CT'))['g']
    scores = sorted((((gagnants == e).sum(), e) for e in {t['equipe_T'][0], t['equipe_CT'][0]}), reverse=True)
    (a, equipe_a), (b, equipe_b) = scores
    fini = (a == 13 and b <= 11) or (a > 13 and a % 3 == 1 and a - 4 <= b <= a - 2)
    return f'{equipe_a} {a} - {b} {equipe_b}', 'ok' if fini else 'à vérifier : score de carte non terminée'


def echec(erreur, dossier):
    texte = ' '.join(str(erreur).replace(str(dossier), '').split())
    return f'échec : {texte[:200] or type(erreur).__name__}'


def traiter_match(match, major, source, fichiers, dossier):
    """Extrait les démos d'un match et calcule une table par carte. Une démo illisible n'arrête pas les autres."""
    cartes = {}
    for d in sortir_demos(source, fichiers, dossier):
        cartes.setdefault(re.sub(r'-p\d+$', '', str(d.with_suffix(''))), []).append(d)       # -p1 et -p2 : la même carte
    if not cartes:
        raise ValueError('aucun .dem dans cette archive')

    tables, lignes = [], []
    for parties in cartes.values():
        ligne = {'match': match, 'demo': ' + '.join(d.name for d in parties)}
        try:
            t = calculs.table_rounds(calculs.ouvrir(parties), match, major)
            score, etat = controler(t)
            ligne |= {'carte': t['carte'][0], 'rounds': t.height, 'score': score, 'etat': etat}
            tables.append(t)
        except KeyboardInterrupt:
            raise
        except BaseException as e:                         # awpy (en Rust) a des erreurs qui ne sont pas des Exception
            ligne['etat'] = echec(e, dossier)
        lignes.append(ligne)

    paires = [' - '.join(sorted({t['equipe_T'][0], t['equipe_CT'][0]})) for t in tables]
    if len(set(paires)) > 1:                               # plusieurs matchs dans la même archive : les équipes les distinguent
        tables = [t.with_columns(match=pl.col('match') + f' ({p})') for t, p in zip(tables, paires)]
    return tables, lignes


def isoler(travail):
    """Un processus neuf par match : s'il plante, les autres continuent. Les démos extraites sont effacées à la fin."""
    with TemporaryDirectory() as dossier, ProcessPoolExecutor(1, mp_context=get_context('spawn')) as processus:
        try:
            return processus.submit(traiter_match, **travail, dossier=Path(dossier)).result()
        except Exception as e:
            return [], [{'match': travail['match'], 'demo': ' + '.join(travail['fichiers']), 'etat': echec(e, dossier)}]


# ---------- Tout le zip ----------
def csv_du_match(sortie, match):
    return sortie / 'par_match' / (re.sub(r'[^\w.-]+', '_', match.replace('/', '__')) + '.csv')


def traiter_tout(travail, sortie, processus):
    """Traite les matchs, plusieurs à la fois. Chaque match fini est écrit aussitôt : on peut arrêter et reprendre."""
    fichier = sortie / 'rapport.csv'
    rapport = pl.read_csv(fichier, schema=RAPPORT) if fichier.exists() else pl.DataFrame(schema=RAPPORT)
    echecs = rapport.filter(pl.col('etat').str.starts_with('échec'))['match']
    finis = {m for m in set(rapport['match']) - set(echecs) if csv_du_match(sortie, m).exists()}
    a_faire = [t for t in travail if t['match'] not in finis]
    print(f'{len(travail)} matchs, dont {len(travail) - len(a_faire)} déjà traités')

    debut = time.time()
    with ThreadPoolExecutor(processus) as fils:
        en_cours = {fils.submit(isoler, t): t['match'] for t in a_faire}
        try:
            for i, f in enumerate(as_completed(en_cours), 1):
                match, (tables, lignes) = en_cours[f], f.result()
                if tables:
                    pl.concat(tables, how='vertical_relaxed').write_csv(csv_du_match(sortie, match))
                rapport = pl.concat([rapport.filter(pl.col('match') != match), pl.DataFrame(lignes, schema=RAPPORT)]).sort('match', 'demo')
                rapport.write_csv(fichier)
                reste = (time.time() - debut) / i * (len(a_faire) - i) / 60
                print(f'[{i}/{len(a_faire)}] {match} : {len(tables)} carte(s), {sum(t.height for t in tables)} rounds',
                      f'(reste {reste:.0f} min)' if i >= processus else '')          # avant, l'estimation est trop haute
                for x in lignes:
                    if x['etat'] != 'ok':
                        print(f"      {x['demo']} : {x['etat']}")
        except KeyboardInterrupt:
            fils.shutdown(cancel_futures=True)
            sys.exit('Arrêté. La même commande reprendra où elle en était.')
    return rapport


def main():
    o = argparse.ArgumentParser(description='Un zip de démos CS2 -> un seul CSV, une ligne par round.')
    o.add_argument('source', type=Path, help='zip de démos (ou dossier)')
    o.add_argument('--major', choices=MAJORS.values(), help='inutile si la ville est dans le nom du zip ou des archives')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', type=Path, default=Path(__file__).parent / 'sortie', help='dossier des résultats (pipeline/sortie par défaut)')
    o = o.parse_args()

    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    if not o.source.exists():
        sys.exit(f'{o.source} est introuvable.')
    try:
        travail = lister_matchs(o.source.resolve(), o.major)
    except ValueError as e:
        sys.exit(f'{o.source.name} : {e}')
    if not travail:
        sys.exit(f'Aucune démo ni archive dans {o.source.name}.')
    (o.sortie / 'par_match').mkdir(parents=True, exist_ok=True)
    calculs.NavMesh('de_dust2'), calculs.Callouts('de_dust2')          # une seule fois, avant les autres processus : télécharge les cartes
    rapport = traiter_tout(travail, o.sortie, o.processus)

    fichiers = sorted((o.sortie / 'par_match').glob('*.csv'))
    if not fichiers:
        sys.exit(f"Aucun round lu. Les raisons sont dans {o.sortie / 'rapport.csv'}.")
    d = calculs.assembler(fichiers, o.test)
    d.write_csv(o.sortie / 'tous_les_rounds.csv')

    print(f"\n{o.sortie / 'tous_les_rounds.csv'} : {d.height} rounds, {d.n_unique(['match', 'carte'])} cartes, {d['match'].n_unique()} matchs")
    if o.test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} matchs")
    for etat in ('échec', 'à vérifier'):
        n = rapport['etat'].str.starts_with(etat).sum()
        if n:
            print(f'{n} démo(s) « {etat} » : voir rapport.csv')
    if d.height < rapport['rounds'].sum():
        print(f"{rapport['rounds'].sum() - d.height} rounds en double retirés : la même démo est dans deux archives")


if __name__ == '__main__':
    main()
