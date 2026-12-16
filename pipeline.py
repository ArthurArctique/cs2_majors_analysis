"""Des démos CS2 -> un seul CSV, une ligne par round.

    python pipeline.py demos

`demos` : un zip, ou le dossier où il est. Dans le zip, une archive par match ; dans chaque archive, un .dem par carte.
Mode d'emploi : README.md. Le plus simple est de passer par le notebook pipeline.ipynb.
Ce fichier s'occupe des archives et du déroulement ; le calcul des colonnes est dans calculs.py.
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import active_children, get_context
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile, ZipFile, is_zipfile

import polars as pl

import calculs

# ville cherchée dans les noms de dossiers et de fichiers -> nom du Major dans donnees_externes/top10_valve.csv
MAJORS = {'copenhag': 'copenhague_2024', 'shanghai': 'shanghai_2024', 'austin': 'austin_2025',
          'budapest': 'budapest_2025', 'cologne': 'cologne_2026', 'singap': 'singapour_2026'}
CARTES = 'ancient|anubis|cache|dust2|inferno|mirage|nuke|overpass|train|vertigo'
FIN_DU_NOM = rf'(-m\d+)?-({CARTES})(-p\d+)?$'           # mouz-vs-spirit-m3-dust2 -> mouz-vs-spirit
ARCHIVES = ('.zip', '.rar', '.7z')
SORTIE = Path(__file__).resolve().parent / 'sortie'
RAPPORT = {'match': pl.String, 'demo': pl.String, 'carte': pl.String, 'rounds': pl.Int64, 'score': pl.String, 'etat': pl.String,
           'fichiers': pl.String}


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


def sans_suffixe(nom):
    return str(PurePosixPath(nom).with_suffix(''))


def plusieurs_matchs(archive):
    """Vrai si cette archive contient d'autres archives, ou les .dem de plusieurs matchs."""
    try:
        noms = lister(archive)
    except (ValueError, BadZipFile):                       # illisible : le rapport le dira
        return False
    debuts = {re.sub(FIN_DU_NOM, '', sans_suffixe(n)) for n in noms if re.search(FIN_DU_NOM, sans_suffixe(n))}
    return any(n.lower().endswith(ARCHIVES) for n in noms) or len(debuts) > 1


def chercher_matchs(source, avant=''):
    """Donne (nom du match, source, fichiers). Un match = une archive qui contient des .dem, ou les .dem en vrac
    qui ont le même nom avant « -m3-dust2 ». Dans un dossier, un zip de plusieurs matchs est ouvert à son tour."""
    matchs = {}
    for n in lister(source):
        nom, archive = sans_suffixe(n), n.lower().endswith(ARCHIVES)
        if archive and source.is_dir() and plusieurs_matchs(source / n):
            yield from chercher_matchs(source / n, f'{avant}{nom}/')
            continue
        if not archive:
            nom = re.sub(FIN_DU_NOM, '', nom)
        matchs.setdefault(nom, []).append(n)
    for nom, fichiers in matchs.items():
        yield avant + nom, source, fichiers


def lister_matchs(source, major=None):
    """Tous les matchs à traiter. Leur Major est celui de la ville trouvée dans les noms, sinon `major`.
    Deux sources qui donnent le même nom, comme un zip et un dossier, sont réunies en un seul match."""
    travail = {}
    for nom, archive, fichiers in chercher_matchs(source, '' if source.is_dir() else f'{source.stem}/'):
        chemin = f'{source.name}/{nom}'.lower()
        villes = sorted((chemin.rfind(v), v) for v in MAJORS if v in chemin)          # la plus à droite : la plus précise
        m = MAJORS[villes[-1][1]] if villes else major
        if not m:
            sys.exit(f"Quel Major pour « {nom} » ? Mettre la ville dans le nom du zip, ou préciser le Major "
                     f"(MAJOR dans le notebook, --major dans le terminal) : {', '.join(MAJORS.values())}.")
        match = f"{m}/{nom.removeprefix(f'{m}/')}"
        travail.setdefault(match, {'match': match, 'major': m, 'sources': []})['sources'].append((archive, fichiers))
    for t in travail.values():
        t['fichiers'] = ' + '.join(n for _, fichiers in t['sources'] for n in fichiers)
    return list(travail.values())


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


def traiter_match(travail, dossier):
    """Extrait les démos d'un match et calcule une table par carte. Une démo illisible n'arrête pas les autres."""
    match, cartes = travail['match'], {}
    for source, fichiers in travail['sources']:
        for d in sortir_demos(source, fichiers, Path(mkdtemp(dir=dossier))):
            cartes.setdefault(re.sub(r'-p\d+$', '', str(d.with_suffix(''))), []).append(d)   # -p1 et -p2 : la même carte
    if not cartes:
        raise ValueError('aucun .dem dans cette archive')

    tables, lignes = [], []
    for parties in cartes.values():
        ligne = {'match': match, 'demo': ' + '.join(d.name for d in parties)}
        try:
            t = calculs.table_rounds(calculs.ouvrir(parties), match, travail['major'])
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
            return processus.submit(traiter_match, travail, dossier).result()
        except Exception as e:
            return [], [{'match': travail['match'], 'demo': travail['fichiers'], 'etat': echec(e, dossier)}]


# ---------- Tout le zip ----------
def csv_du_match(sortie, match):
    return sortie / 'par_match' / (re.sub(r'[^\w.-]+', '_', match.replace('/', '__')) + '.csv')


def traiter_tout(travail, sortie, processus):
    """Traite les matchs, plusieurs à la fois. Chaque match fini est écrit aussitôt : on peut arrêter et reprendre."""
    fichier = sortie / 'rapport.csv'
    rapport = pl.read_csv(fichier, schema=RAPPORT) if fichier.exists() else pl.DataFrame(schema=RAPPORT)
    echecs = set(rapport.filter(pl.col('etat').str.starts_with('échec'))['match'])
    finis = {x for x in rapport.select('match', 'fichiers').iter_rows() if x[0] not in echecs and csv_du_match(sortie, x[0]).exists()}
    a_faire = [t for t in travail if (t['match'], t['fichiers']) not in finis]      # une carte ajoutée à un match le fait refaire
    print(f'{len(travail)} match(s), dont {len(travail) - len(a_faire)} déjà traité(s)')

    debut = time.time()
    with ThreadPoolExecutor(processus) as fils:
        en_cours = {fils.submit(isoler, t): t for t in a_faire}
        try:
            for i, f in enumerate(as_completed(en_cours), 1):
                match, (tables, lignes) = en_cours[f]['match'], f.result()
                lignes = [x | {'fichiers': en_cours[f]['fichiers']} for x in lignes]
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
            fils.shutdown(wait=False, cancel_futures=True)
            for p in active_children():                    # sinon, un notebook attendrait la fin des matchs en cours
                p.terminate()
            sys.exit('Arrêté. Relancer reprendra où on en était.')
    return rapport


def lancer(source, major=None, test=(), processus=3, sortie=SORTIE):
    """Toute la pipeline : écrit les CSV dans le dossier `sortie` et renvoie la table de tous les rounds."""
    source, sortie = Path(source).expanduser(), Path(sortie).expanduser()
    test = [test] if isinstance(test, str) else list(test)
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
    calculs.NavMesh('de_dust2'), calculs.Callouts('de_dust2')          # une seule fois, avant les autres processus : télécharge les cartes
    rapport = traiter_tout(travail, sortie, processus)

    fichiers = sorted((sortie / 'par_match').glob('*.csv'))
    if not fichiers:
        sys.exit(f'Aucun round lu. Les raisons sont dans {sortie.name}/rapport.csv.')
    d = calculs.assembler(fichiers, test)
    d.write_csv(sortie / 'tous_les_rounds.csv')

    print(f"\n{sortie.name}/tous_les_rounds.csv : {d.height} rounds, {d.n_unique(['match', 'carte'])} carte(s), {d['match'].n_unique()} match(s)")
    if test:
        print(f"Jeu de test : {d.filter(pl.col('jeu') == 'test')['match'].n_unique()} match(s)")
    for etat in ('échec', 'à vérifier'):
        n = rapport['etat'].str.starts_with(etat).sum()
        if n:
            print(f'{n} démo(s) « {etat} » : voir {sortie.name}/rapport.csv')
    if d.height < rapport['rounds'].sum():
        print(f"{rapport['rounds'].sum() - d.height} rounds en double retirés : la même démo est dans deux archives")
    return d


def main():
    o = argparse.ArgumentParser(description='Des démos CS2 -> un seul CSV, une ligne par round.')
    o.add_argument('source', help='zip de démos, ou dossier')
    o.add_argument('--major', help='Major des démos dont le zip, le dossier ou l\'archive ne donne pas la ville')
    o.add_argument('--test', nargs='+', default=[], metavar='TEXTE', help='matchs gardés pour le test : un Major ou un morceau de leur nom')
    o.add_argument('--processus', type=int, default=3, help='nombre de matchs traités en même temps (3 par défaut)')
    o.add_argument('--sortie', default=SORTIE, help='dossier des résultats (sortie/ par défaut)')
    o = o.parse_args()
    sys.stdout.reconfigure(line_buffering=True, errors='replace')
    lancer(o.source, o.major, o.test, o.processus, o.sortie)


if __name__ == '__main__':
    main()
