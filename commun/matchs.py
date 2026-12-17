"""Trouver les démos et les traiter match par match. Ce fichier sert aux deux pipelines.

Une source est un dossier, un zip, ou un lien Kaggle (https://www.kaggle.com/datasets/proprietaire/jeu).
Les démos d'un lien Kaggle sont téléchargées un match à la fois, puis effacées dès que leur table est calculée.
"""
import json
import re
import shutil
import ssl
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from http.client import HTTPException
from multiprocessing import active_children, get_context
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

import certifi
import polars as pl
from tqdm import tqdm

import calculs

# ville cherchée dans les noms de dossiers et de fichiers -> nom du Major dans top10_valve.csv, du plus ancien au plus récent
MAJORS = {'copenhag': 'copenhague_2024', 'shanghai': 'shanghai_2024', 'austin': 'austin_2025',
          'budapest': 'budapest_2025', 'cologne': 'cologne_2026', 'singap': 'singapour_2026'}
CARTES = 'ancient|anubis|cache|dust2|inferno|mirage|nuke|overpass|train|vertigo'
FIN_DU_NOM = rf'(-m\d+)?-({CARTES})(-p\d+)?$'           # mouz-vs-spirit-m3-dust2 -> mouz-vs-spirit
ARCHIVES = ('.zip', '.rar', '.7z')
RAPPORT = {'match': pl.String, 'demo': pl.String, 'carte': pl.String, 'rounds': pl.Int64, 'lignes': pl.Int64,
           'score': pl.String, 'etat': pl.String, 'fichiers': pl.String}


# ---------- Kaggle ----------
class Kaggle:
    """Un jeu de données public de Kaggle. Pas besoin de compte."""
    API = 'https://www.kaggle.com/api/v1/datasets'

    def __init__(self, lien):
        morceaux = urlparse(lien).path.strip('/').split('/')                  # datasets / malekbennabi / cs2-exemple
        if 'kaggle.com' not in urlparse(lien).netloc or morceaux[0] != 'datasets' or len(morceaux) < 3:
            sys.exit(f'Lien non reconnu : {lien}. Il doit ressembler à https://www.kaggle.com/datasets/proprietaire/jeu')
        self.jeu, self.name = '/'.join(morceaux[1:3]), morceaux[2]
        self.tailles, page = {}, ''
        while page is not None:                                               # la liste des fichiers arrive par pages de 200
            with self.ouvrir(f'list/{self.jeu}?' + urlencode({'pageSize': 200, 'pageToken': page})) as r:
                d = json.load(r)
            self.tailles |= {f['name']: f['totalBytes'] for f in d['datasetFiles']}
            page = d.get('nextPageToken') or None

    def ouvrir(self, chemin, debut=0):
        """Ouvre une adresse de Kaggle, à partir de l'octet `debut`."""
        demande = Request(f'{self.API}/{chemin}', headers={'Range': f'bytes={debut}-'} if debut else {})
        return urlopen(demande, context=ssl.create_default_context(cafile=certifi.where()), timeout=60)

    def telecharger(self, nom, dossier, essais=6):
        """Télécharge un fichier. Après une coupure, reprend là où il s'était arrêté."""
        cible, erreur = dossier / PurePosixPath(nom).name, 'coupure'
        for essai in range(essais):
            deja = cible.stat().st_size if cible.exists() else 0
            try:
                with self.ouvrir(f'download/{self.jeu}/{quote(nom, safe="")}', deja) as r:
                    with open(cible, 'ab' if r.status == 206 else 'wb') as f:
                        shutil.copyfileobj(r, f, 1 << 20)
            except (OSError, HTTPException) as e:
                erreur = e
            if cible.exists() and cible.stat().st_size == self.tailles[nom]:
                return cible
            time.sleep(5 * 2 ** essai)                                        # 5 s, 10 s, 20 s...
        raise ValueError(f'téléchargement impossible ({erreur})')


# ---------- Dossiers et archives ----------
def tar(*options):
    """Lit les .rar et .7z avec bsdtar, qui est le `tar` de macOS et de Windows."""
    r = subprocess.run([shutil.which('bsdtar') or 'tar', *map(str, options)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f'archive illisible : {r.stderr.strip()[-150:]}')
    return r.stdout.splitlines()


def lister(source):
    """Les .dem et les archives d'une source, sans les fichiers cachés que macOS ajoute."""
    if isinstance(source, Kaggle):
        noms = source.tailles
    elif source.is_dir():
        noms = [f.relative_to(source).as_posix() for f in source.rglob('*')]
    elif is_zipfile(source):
        with ZipFile(source) as z:
            noms = z.namelist()
    else:
        noms = tar('-tf', source)
    return sorted(n for n in noms if n.lower().endswith(('.dem', *ARCHIVES)) and not re.search(r'(^|/)(__MACOSX/|\._)', n))


def extraire(source, noms, dossier):
    """Sort ces fichiers de l'archive, ou les télécharge. Dans un dossier, ils sont lus sur place."""
    if isinstance(source, Kaggle):
        return [source.telecharger(n, dossier) for n in noms]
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


# ---------- Trouver les matchs ----------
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
        if archive and isinstance(source, Path) and source.is_dir() and plusieurs_matchs(source / n):
            yield from chercher_matchs(source / n, f'{avant}{nom}/')
            continue
        if not archive:
            nom = re.sub(FIN_DU_NOM, '', nom)
        matchs.setdefault(nom, []).append(n)
    for nom, fichiers in matchs.items():
        yield avant + nom, source, fichiers


def lister_matchs(sources, major=None):
    """Tous les matchs à traiter. Leur Major est celui de la ville trouvée dans les noms, sinon `major`.
    Deux sources qui donnent le même nom, comme un zip et un dossier, sont réunies en un seul match."""
    travail = {}
    for source in sources:
        un_zip = isinstance(source, Path) and not source.is_dir()
        for nom, origine, fichiers in chercher_matchs(source, f'{source.stem}/' if un_zip else ''):
            chemin = f'{source.name}/{nom}'.lower()
            villes = sorted((chemin.rfind(v), v) for v in MAJORS if v in chemin)      # la plus à droite : la plus précise
            m = MAJORS[villes[-1][1]] if villes else major
            if not m:
                sys.exit(f"Quel Major pour « {nom} » ? Mettre la ville dans le nom du zip, ou préciser le Major "
                         f"(MAJOR dans le notebook, --major dans le terminal) : {', '.join(MAJORS.values())}.")
            match = f"{m}/{nom.removeprefix(f'{m}/')}"
            travail.setdefault(match, {'match': match, 'major': m, 'sources': []})['sources'].append((origine, fichiers))
    for t in travail.values():
        t['fichiers'] = ' + '.join(n for _, fichiers in t['sources'] for n in fichiers)
    return list(travail.values())


def ouvrir_sources(source):
    """Un dossier, un zip ou un lien Kaggle ; ou une liste de plusieurs."""
    sources = []
    for s in [source] if isinstance(source, (str, Path)) else source:
        if str(s).startswith(('http://', 'https://')):
            try:
                sources.append(Kaggle(s))
            except OSError as e:
                sys.exit(f'Kaggle ne répond pas pour {s} : {e}')
        elif Path(s).expanduser().exists():
            sources.append(Path(s).expanduser().resolve())
        else:
            sys.exit(f'{s} est introuvable. Donner un lien Kaggle, le dossier des démos, ou le chemin du zip.')
    return sources


# ---------- Un match ----------
def controler(t):
    """Le score, et « ok » si c'est celui d'une carte terminée : 13 rounds gagnés, ou 16, 19, 22... en prolongation."""
    r = t.unique('round', maintain_order=True)
    gagnants = r.select(g=pl.when(pl.col('vainqueur') == 'T').then('equipe_T').otherwise('equipe_CT'))['g']
    scores = sorted((((gagnants == e).sum(), e) for e in {r['equipe_T'][0], r['equipe_CT'][0]}), reverse=True)
    (a, equipe_a), (b, equipe_b) = scores
    fini, score = (a == 13 and b <= 11) or (a > 13 and a % 3 == 1 and a - 4 <= b <= a - 2), f'{equipe_a} {a} - {b} {equipe_b}'
    if r['round'][0] > 1:
        return score, f"incomplet : les rounds 1 à {r['round'][0] - 1} manquent"
    return score, 'ok' if fini else 'à vérifier : score de carte non terminée'


def echec(erreur, dossier):
    texte = ' '.join(str(erreur).replace(str(dossier), '').split())
    return f'échec : {texte[:200] or type(erreur).__name__}'


def traiter_match(travail, dossier, calculer):
    """Récupère les démos d'un match et calcule une table par carte. Une démo illisible n'arrête pas les autres."""
    match, cartes = travail['match'], {}
    for source, fichiers in travail['sources']:
        for d in sortir_demos(source, fichiers, Path(mkdtemp(dir=dossier))):
            cartes.setdefault(re.sub(r'-p\d+$', '', str(d.with_suffix(''))), []).append(d)   # -p1 et -p2 : la même carte
    if not cartes:
        raise ValueError('aucun .dem dans cette archive')

    tables, lignes = [], []
    for nom, parties in cartes.items():
        ligne = {'match': match, 'demo': ' + '.join(d.name for d in parties)}
        numero = re.search(rf'-m(\d+)-({CARTES})$', nom)                      # mouz-vs-spirit-m3-dust2 -> 3
        try:
            t = calculer(calculs.ouvrir(parties, Path(dossier)), match, travail['major'], int(numero[1]) if numero else 1)
            score, etat = controler(t)
            ligne |= {'carte': t['carte'][0], 'rounds': t['round'].n_unique(), 'lignes': t.height, 'score': score, 'etat': etat}
            tables.append(t)
        except KeyboardInterrupt:
            raise
        except BaseException as e:                         # awpy (en Rust) a des erreurs qui ne sont pas des Exception
            ligne['etat'] = echec(e, dossier)
        lignes.append(ligne)

    paires = [' - '.join(sorted(t.select(calculs.nom_simple('equipe_T'), calculs.nom_simple('equipe_CT')).row(0))) for t in tables]
    if len(set(paires)) > 1:                               # plusieurs matchs dans la même archive : les équipes les distinguent
        tables = [t.with_columns(match=pl.col('match') + f' ({p})') for t, p in zip(tables, paires)]
    return tables, lignes


def isoler(travail, calculer):
    """Un processus neuf par match : s'il plante, les autres continuent. Les démos récupérées sont effacées à la fin."""
    with TemporaryDirectory() as dossier, ProcessPoolExecutor(1, mp_context=get_context('spawn')) as processus:
        try:
            return processus.submit(traiter_match, travail, dossier, calculer).result()
        except Exception as e:
            return [], [{'match': travail['match'], 'demo': travail['fichiers'], 'etat': echec(e, dossier)}]


# ---------- Tous les matchs ----------
def table_du_match(sortie, match, format):
    return sortie / 'par_match' / (re.sub(r'[^\w.-]+', '_', match.replace('/', '__')) + format)


def traiter_tout(travail, sortie, calculer, processus, format):
    """Traite les matchs, plusieurs à la fois. Chaque match fini est écrit aussitôt : on peut arrêter et reprendre."""
    fichier = sortie / 'rapport.csv'
    rapport = pl.read_csv(fichier, schema=RAPPORT) if fichier.exists() else pl.DataFrame(schema=RAPPORT)
    echecs = set(rapport.filter(pl.col('etat').str.starts_with('échec'))['match'])
    finis = {x for x in rapport.select('match', 'fichiers').iter_rows()
             if x[0] not in echecs and table_du_match(sortie, x[0], format).exists()}
    a_faire = [t for t in travail if (t['match'], t['fichiers']) not in finis]      # une carte ajoutée à un match le fait refaire
    print(f'{len(travail)} match(s), dont {len(travail) - len(a_faire)} déjà traité(s)')
    octets = sum(s.tailles[n] for t in a_faire for s, noms in t['sources'] if isinstance(s, Kaggle) for n in noms)
    if octets:
        print(f'{octets / 1e9:.0f} Go à télécharger, effacés au fur et à mesure')

    barre = tqdm(total=len(travail), initial=len(travail) - len(a_faire), desc='Matchs', unit='match',
                 smoothing=0, file=sys.stdout)                         # smoothing=0 : temps restant d'après la vitesse moyenne
    with ThreadPoolExecutor(processus) as fils, barre:
        en_cours = {fils.submit(isoler, t, calculer): t for t in a_faire}
        attendus = set(en_cours)
        try:
            while attendus:
                termines, attendus = wait(attendus, timeout=1, return_when=FIRST_COMPLETED)
                for f in termines:
                    travail_fini, (tables, lignes) = en_cours[f], f.result()
                    match = travail_fini['match']
                    lignes = [x | {'fichiers': travail_fini['fichiers']} for x in lignes]
                    if tables:
                        t, cible = pl.concat(tables, how='vertical_relaxed'), table_du_match(sortie, match, format)
                        t.write_csv(cible) if format == '.csv' else t.write_parquet(cible)
                    rapport = pl.concat([rapport.filter(pl.col('match') != match), pl.DataFrame(lignes, schema=RAPPORT)]).sort('match', 'demo')
                    rapport.write_csv(fichier)
                    for x in lignes:
                        if x['etat'] != 'ok':
                            barre.write(f"{travail_fini['major']}, {x['demo']} : {x['etat']}")
                    barre.update()
                barre.refresh()                                       # chaque seconde : le temps avance aussi entre deux matchs
        except KeyboardInterrupt:
            fils.shutdown(wait=False, cancel_futures=True)
            for p in active_children():                    # sinon, un notebook attendrait la fin des matchs en cours
                p.terminate()
            sys.exit('Arrêté. Relancer reprendra où on en était.')
    return rapport


def traiter(source, major, sortie, calculer, processus, format):
    """De la source aux tables par match, dans sortie/par_match. Renvoie leurs chemins et le rapport."""
    if major and major not in MAJORS.values():
        sys.exit(f"Major inconnu : {major}. Choisir parmi {', '.join(MAJORS.values())}.")
    try:
        travail = lister_matchs(ouvrir_sources(source), major)
    except (ValueError, BadZipFile) as e:
        sys.exit(f'{source} : {e}')
    if not travail:
        sys.exit(f'Aucune démo ni archive dans {source}.')
    (sortie / 'par_match').mkdir(parents=True, exist_ok=True)
    calculs.NavMesh('de_dust2'), calculs.Callouts('de_dust2')          # une seule fois, avant les autres processus : télécharge les cartes
    rapport = traiter_tout(travail, sortie, calculer, processus, format)
    fichiers = sorted(f for f in (sortie / 'par_match').glob(f'*{format}') if not f.name.startswith('.'))
    if not fichiers:
        sys.exit(f'Aucun round lu. Les raisons sont dans {court(sortie)}/rapport.csv.')
    return fichiers, rapport


def court(chemin):
    """Le chemin depuis le dossier courant, s'il s'y trouve."""
    return chemin.relative_to(Path.cwd()) if chemin.is_relative_to(Path.cwd()) else chemin


def resumer(rapport, sortie):
    """Dit combien de démos ont posé problème."""
    for etat in ('échec', 'à vérifier', 'incomplet'):
        n = rapport['etat'].str.starts_with(etat).sum()
        if n:
            print(f'{n} démo(s) « {etat} » : voir {court(sortie)}/rapport.csv')
