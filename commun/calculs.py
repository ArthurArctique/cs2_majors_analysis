"""Lire une démo et en tirer les rounds, la carte, l'économie et le rating. Ce fichier sert aux deux pipelines.

Les calculs sont expliqués un par un dans un_round_une_ligne/02_dem_vers_csv.ipynb.
Fin des noms : _T, _CT : l'équipe qui joue ce camp dans ce round ; _prec : ses rounds précédents, sur cette carte.
"""
import os
from math import cos, radians, sin
from mmap import ACCESS_READ, mmap
from pathlib import Path
from tempfile import mkdtemp

import certifi
import polars as pl

os.environ.setdefault('SSL_CERT_FILE', certifi.where())   # permet à awpy de télécharger ses cartes
from awpy import Demo, InvalidDemoError, NavMesh
from awpy.callouts import Callouts
from awpy.map_control import map_control_at

TOP10 = Path(__file__).resolve().parent / 'top10_valve.csv'
S = 64                                                    # ticks par seconde

camp = lambda col: pl.col(col).replace_strict({'terrorist': 'T', 'counter-terrorist': 'CT'}, default=None, return_dtype=pl.String)
ADVERSE = pl.col('attacker_side') != pl.col('victim_side')   # faux aussi quand il n'y a pas d'attaquant
UTILITAIRES = ['inferno', 'molotov', 'incgrenade', 'hegrenade', 'flashbang', 'smokegrenade', 'decoy']   # « armes » des kills aux grenades


# ---------- Ouvrir une démo -------------------------------------------------------------------------------------------
class Enregistrement:
    """Une carte, enregistrée dans un fichier ou dans plusieurs (…-p1.dem, …-p2.dem), lue comme une seule démo awpy.
    Les ticks repartent de zéro dans chaque fichier : on ajoute 10 millions à ceux du 2e, 20 millions à ceux du 3e...
    awpy sait aussi réunir des fichiers, mais il refuse ceux qui sont coupés en plein round."""
    SAUT = 10_000_000

    def __init__(self, parties):
        self.parties, self.header = parties, parties[0].header

    def reunir(self, tables):
        return pl.concat([t.with_columns(pl.col([c for c in t.columns if c.endswith('tick')]) + i * self.SAUT) for i, t in tables])

    def __getattr__(self, nom):                           # demo.rounds, demo.kills...
        return self.reunir((i, getattr(d, nom)) for i, d in enumerate(self.parties))

    def load(self, *noms):                                # demandé par map_control_at
        for d in self.parties:
            d.load(*noms)

    def lire(self, ticks):
        par_fichier = {}
        for t in ticks:
            par_fichier.setdefault(t // self.SAUT, []).append(t % self.SAUT)
        return self.reunir((i, self.parties[i].snapshots(ticks=x)) for i, x in par_fichier.items())

    def snapshots(self, ticks, part=None):
        """Les joueurs à chaque tick demandé. Quelques ticks manquent dans les démos : on prend alors le dernier enregistré avant eux."""
        absents, tables = {ticks} if isinstance(ticks, int) else set(ticks), []
        for recul in range(S):                            # une seconde au plus
            t = self.lire(sorted(x - recul for x in absents)).with_columns(pl.col('tick') + recul)
            tables.append(t)
            absents -= set(t['tick'])
            if not absents:
                break
        return pl.concat(tables)


def couper(fichier, dossier, avant=float('inf')):
    """Copie dans `dossier` le début d'une démo, jusqu'à ce tick ou jusqu'à sa dernière commande complète.
    Une démo est un en-tête de 16 octets, puis des commandes : un type, un tick, une taille, et `taille` octets."""
    with open(fichier, 'rb') as f, mmap(f.fileno(), 0, access=ACCESS_READ) as m:
        def nombre(p):                                    # écrit par paquets de 7 bits, le dernier est sous 128
            n, decalage = m[p] & 127, 0
            while m[p] > 127:
                p, decalage = p + 1, decalage + 7
                n |= (m[p] & 127) << decalage
            return n, p + 1

        fin = 16
        while fin < len(m):
            try:
                _, p = nombre(fin)
                tick, p = nombre(p)
                taille, p = nombre(p)
            except IndexError:                            # le fichier s'arrête au milieu d'un nombre
                break
            if p + taille > len(m) or avant <= tick < 2 ** 31:          # au-delà : le tick -1 des réglages du début
                break
            fin = p + taille
        copie = Path(mkdtemp(dir=dossier)) / 'debut.dem'
        copie.write_bytes(m[:8] + bytes(8) + m[16:fin])   # l'en-tête ne renvoie plus au résumé de fin, qui n'est pas copié
    return Demo(copie)


def ouvrir(fichiers, dossier):
    """Une carte, dans un seul fichier ou en plusieurs parties. Deux défauts sont réparés sur une copie, dans `dossier` :
    - la fin du fichier manque : awpy refuse la démo, on lui donne ce qui est complet ;
    - le serveur a relancé la carte en plein match : awpy oublie les rounds d'avant, on les lit dans une copie qui s'arrête là."""
    parties = []
    for f in fichiers:
        d = Demo(f)
        try:
            d.rounds
        except InvalidDemoError:
            d = couper(f, dossier)
        e = d.events
        if (not d.rounds.height or d.rounds['round_num'][0] > 1) and 'begin_new_match' in e and 'round_freeze_end' in e:
            for relance in e['begin_new_match']['tick']:
                if relance > e['round_freeze_end']['tick'][0]:
                    parties.append(couper(f, dossier, relance - S))
        parties.append(d)
    return Enregistrement([d for d in parties if d.rounds.height] or parties)      # on se passe d'une partie sans round complet


# ---------- Rounds ----------------------------------------------------------------------------------------------------
def dans_round(df, r, tick='tick', fin='fin'):
    """Garde les événements entre la fin du freeze time et la fin du round, et leur ajoute `round`."""
    bornes = r.select('round', 'gel', limite=fin).sort('gel')
    return (df.sort(tick).join_asof(bornes, left_on=tick, right_on='gel', strategy='backward')
              .filter(pl.col(tick) <= pl.col('limite')).drop('gel', 'limite'))


def lire_rounds(demo):
    """Une ligne par round : ticks, cibles, équipe de chaque camp, mi-temps."""
    couteau = pl.col('is_knife_round')
    r = (demo.rounds.sort('freeze_end_tick').unique('round_num', keep='last', maintain_order=True)          # un round rejoué ne compte qu'une fois
             .with_columns(vainqueur=camp('winner_side'), couteaux=couteau.sum())
             .filter(~couteau & pl.col('vainqueur').is_not_null() & pl.col('freeze_end_tick').is_not_null()))
    premier = r['round_num'][0] - r['couteaux'][0]                  # 1, sauf si le début de la carte manque
    r = (r.with_row_index('round', offset=premier)
             .select('round', 'vainqueur', gel='freeze_end_tick', fin='end_tick',
                     debut='start_tick', fin_off=pl.coalesce('official_end_tick', pl.col('end_tick') + 1)))   # parfois vide au dernier round
    equipe = demo.players.filter(pl.col('team_clan_name').is_not_null()).select('steamid', equipe='team_clan_name')
    equipes = (demo.snapshots(ticks=r['gel'].to_list()).join(equipe, on='steamid')
                   .group_by(gel='tick', camp=camp('side')).agg(pl.col('equipe').mode().first())
                   .pivot(on='camp', index='gel', values='equipe').select('gel', equipe_T='T', equipe_CT='CT'))
    pose = (dans_round(demo.bomb.filter(pl.col('event') == 'finish_plant'), r)
                .group_by('round').agg(pose=pl.col('tick').min(), site=pl.col('bombsite').first(), lieu_pose=pl.concat_list('x', 'y', 'z').first()))
    site = pl.col('site').replace_strict({'A': 1, 'B': 2}, default=None, return_dtype=pl.Int32)
    if equipes.drop_nulls().height < r.height:
        raise ValueError("nom d'équipe introuvable")
    return (r.join(equipes, on='gel', how='left').join(pose, on='round', how='left').sort('round')
             .with_columns(site=pl.when(pl.col('pose').is_null()).then(0).otherwise(site), mi_temps=pl.col('equipe_T').rle_id()))


def points_avant(r):
    """Les points de chaque équipe avant le premier round lu : 0, sauf si le début de la carte manque.
    Dans ce cas, le nombre de rounds joués donne le score final (13 points pour gagner, puis 16, 19, 22... en prolongation)."""
    dernier = r.row(-1, named=True)
    joues = dernier['round']
    but = 13 if joues <= 24 else 16 + 3 * ((joues - 25) // 6)
    gagne = r.select(equipe=pl.when(pl.col('vainqueur') == 'T').then('equipe_T').otherwise('equipe_CT')).group_by('equipe').len('points')
    equipes = pl.DataFrame({'equipe': [dernier['equipe_T'], dernier['equipe_CT']]})
    final = pl.when(pl.col('equipe') == dernier[f"equipe_{dernier['vainqueur']}"]).then(but).otherwise(joues - but)
    avant = equipes.join(gagne, on='equipe', how='left').select('equipe', avant=final - pl.col('points').fill_null(0))
    return avant if r['round'][0] > 1 else avant.with_columns(avant=pl.lit(0))


# ---------- Carte -----------------------------------------------------------------------------------------------------
SONDES = [(d * cos(radians(a)), d * sin(radians(a))) for d in (0, 50, 100) for a in range(0, 360, 45)]


def lire_carte(demo, r):
    """Une ligne par aire de marche : surface, moitié CT ou non, temps de trajet (s) vers chaque site.
    Renvoie aussi la fonction sol(x, y, z) : aire sous un point, et sa hauteur au-dessus d'elle (vide hors de la carte)."""
    nom = demo.header['map_name']
    nav, zones = NavMesh(nom), Callouts(nom)
    aires = nav.areas.select('area_id', 'size', x='centroid_x', y='centroid_y', z='centroid_z')
    ids, alt = aires['area_id'].to_list(), dict(aires.select('area_id', 'z').iter_rows())
    ecart = lambda x, y, z: (pl.col('x') - x) ** 2 + (pl.col('y') - y) ** 2 + (pl.col('z') - z) ** 2

    def sol(x, y, z):
        trouvees = {nav.find_area((x + dx, y + dy, z)) for dx, dy in SONDES} - {None}   # jusqu'à 100 unités autour
        if not trouvees:
            return aires.sort(ecart(x, y, z))['area_id'][0], None
        i = min(trouvees, key=lambda a: abs(z - alt[a]))
        return i, z - alt[i]

    def milieu(points):
        """Le point le plus proche de la position médiane."""
        mediane = points.select(pl.median('x', 'y', 'z')).row(0)
        return points.sort(ecart(*mediane)).row(0, named=True)

    temps = lambda trajets: pl.Series([nav.travel_time(a, b) for a, b in trajets], dtype=pl.Float64)
    joueurs = demo.snapshots(ticks=r['gel'].to_list()).with_columns(camp=camp('side'))
    for c in ('T', 'CT'):
        m = milieu(joueurs.filter(pl.col('camp') == c))
        depart = sol(m['x'], m['y'], m['z'])[0]
        aires = aires.with_columns(temps((depart, i) for i in ids).alias(f'depuis_{c}'))

    # centre d'un site : parmi ses aires accessibles à pied (sur Ancient, le milieu du site A est le dessus d'une caisse)
    lieu = pl.Series([zones.place_name((x, y, z + 10)) for x, y, z in aires.select('x', 'y', 'z').iter_rows()], dtype=pl.String)
    for s in 'AB':
        centre = milieu(aires.filter(pl.col('depuis_T').is_not_null() & (lieu == f'Bombsite{s}')))['area_id']
        aires = aires.with_columns(temps((i, centre) for i in ids).alias(f'vers_{s}'))
    return aires.with_columns(moitie_CT=(pl.col('depuis_CT') < pl.col('depuis_T')).fill_null(False)), sol


def completer_sites(r, aires, sol):
    """Si awpy ne connaît pas le site d'une pose, on prend le plus proche à pied de la bombe."""
    def plus_proche(x, y, z):
        A, B = aires.filter(pl.col('area_id') == sol(x, y, z)[0]).select('vers_A', 'vers_B').row(0)
        return 2 if A is None or (B is not None and B < A) else 1
    sites = [plus_proche(*lieu) if site is None else site for site, lieu in r.select('site', 'lieu_pose').iter_rows()]
    return r.with_columns(site=pl.Series(sites, dtype=pl.Int32))


def zone_T(demo, tick, aires):
    """Part de la moitié CT (en surface) qu'un T atteint avant tout CT, à un instant donné."""
    moitie = aires.filter('moitie_CT').select('area_id', 'size')
    tenue = map_control_at(demo, tick, method='reachability').filter(pl.col('control') == 't').select('area_id')
    return moitie.join(tenue, on='area_id')['size'].sum() / moitie['size'].sum()


# ---------- Économie et matériel --------------------------------------------------------------------------------------
def niveau_achat(valeur, awp):
    """Le niveau d'équipement d'une équipe, d'après sa valeur en $ et son nombre d'AWP."""
    return (pl.when(valeur < 5000).then(pl.lit('full_eco')).when(valeur < 10000).then(pl.lit('eco'))
              .when(valeur < 20000).then(pl.lit('force')).when(awp == 0).then(pl.lit('buy')).otherwise(pl.lit('full_buy')))


def economie(demo, r):
    """Matériel et argent de chaque camp à la fin du freeze time (somme sur les 5 joueurs)."""
    arme = pl.col('primary_weapon')
    e = (demo.snapshots(ticks=r['gel'].to_list()).join(r.select('round', tick='gel'), on='tick')
             .group_by('round', camp=camp('side')).agg(
                 valeur_equip=pl.col('equipment_value').sum(), argent=pl.col('money').sum(),
                 equip_debut=pl.col('equipment_value_round_start').sum(), armure=pl.col('armor').sum(),
                 casques=pl.col('has_helmet').sum(), kits=pl.col('has_defuser').sum(),
                 armes_principales=arme.is_not_null().sum(), awp=(arme == 'awp').sum(),
                 flash_en_main=pl.col('flashbangs').sum(), smoke_en_main=pl.col('smoke_grenades').sum(),
                 he_en_main=pl.col('he_grenades').sum(), molotov_en_main=pl.col('fire_grenades').sum()))
    pistol = pl.col('round').is_in([1, 13])                         # le premier round de chaque mi-temps
    return e.with_columns(type_achat=pl.when(pistol).then(pl.lit('pistol')).otherwise(niveau_achat(pl.col('valeur_equip'), pl.col('awp'))))


# ---------- Rating ----------------------------------------------------------------------------------------------------
# % de rounds gagnés par les T selon les joueurs en vie (table publiée par HLTV) : clé = T en vie, colonnes = 5 à 1 CT en vie
GAIN_T = {5: [48.8, 70.2, 89.0, 98.1, 99.9], 4: [31.5, 52.5, 76.9, 94.2, 99.6], 3: [14.3, 30.0, 54.6, 81.9, 97.4],
          2: [3.2, 9.9, 25.8, 54.7, 87.0], 1: [0.2, 0.9, 4.5, 18.9, 55.1]}


def degats_reels(demo, r, fin='fin'):
    """Les coups portés aux adversaires, avec les dégâts réels dans `reel`.
    dmg_health compte les dégâts au-delà de la vie restante : on plafonne par la vie d'avant le coup."""
    return (dans_round(demo.damages, r, fin=fin)
                .with_columns(vie=pl.col('health_post').shift(1).over('round', 'victim_steamid').fill_null(100))
                .with_columns(reel=pl.min_horizontal('dmg_health', 'vie')).filter(ADVERSE))


def rating(demo, r):
    """Rating 3.0 approché de chaque joueur dans chaque round (coefficients du projet cs2-stats), et dégâts réels."""
    j = (demo.snapshots(ticks=r['gel'].to_list()).join(r.select('round', tick='gel'), on='tick')
             .select('round', 'steamid', 'name', camp=camp('side'), awp=pl.col('primary_weapon') == 'awp'))
    morts = demo.kills.filter(pl.col('victim_side').is_in(['terrorist', 'counter-terrorist']))
    kills = dans_round(morts, r, fin='fin_off').with_columns(adverse=ADVERSE.fill_null(False))
    degats = degats_reels(demo, r, fin='fin_off').group_by('round', steamid='attacker_steamid').agg(degats=pl.col('reel').sum())

    # swing : ce que chaque kill change à la probabilité de gagner, gagné par le tueur et perdu par la victime
    swing = []
    for (n,), k in kills.group_by('round', maintain_order=True):
        vie, p = {'terrorist': 5, 'counter-terrorist': 5}, 48.8
        for x in k.iter_rows(named=True):
            vie[x['victim_side']] -= 1
            t, ct = vie['terrorist'], vie['counter-terrorist']
            q = 100.0 if ct <= 0 else 0.0 if t <= 0 else GAIN_T[t][5 - ct]
            swing.append((n, x['victim_steamid'], -abs(q - p)))
            if x['adverse']:
                swing.append((n, x['attacker_steamid'], abs(q - p)))
            p = q
    swing = pl.DataFrame(swing, schema={'round': j['round'].dtype, 'steamid': pl.UInt64, 'swing': pl.Float64}, orient='row')

    for t in (kills.filter('adverse').group_by('round', steamid='attacker_steamid').agg(k=pl.len()),
              kills.filter(pl.col('assister_side') != pl.col('victim_side')).group_by('round', steamid='assister_steamid').agg(a=pl.len()),
              kills.group_by('round', steamid='victim_steamid').agg(d=pl.len(), venge=pl.col('victim_traded').any()),
              swing.group_by('round', 'steamid').agg(pl.col('swing').sum()), degats):
        j = j.join(t, on=['round', 'steamid'], how='left')
    j = j.with_columns(pl.col('k', 'a', 'd', 'swing', 'degats').fill_null(0), pl.col('venge').fill_null(False))
    kast = (pl.col('k') > 0) | (pl.col('a') > 0) | (pl.col('d') == 0) | pl.col('venge')
    return j.with_columns(rating=0.4912 + 0.4436 * pl.col('k') + 0.004305 * pl.col('degats') - 0.3626 * pl.col('d')
                                 + 0.2927 * kast + 0.2229 * (pl.col('k') >= 2) + 0.03987 * pl.col('swing'))


# ---------- Les équipes, round par round -------------------------------------------------------------------------------
def equipes_par_round(demo, r):
    """Deux lignes par round (T et CT) : résultat, poses, ADR, et rating de l'AWPer de l'équipe."""
    b = pl.concat([r.select('round', 'mi_temps', camp=pl.lit(c), equipe=f'equipe_{c}', un=pl.lit(1), joue_T=pl.lit(int(c == 'T')),
                            gagne=(pl.col('vainqueur') == c).cast(pl.Int32),
                            pose_A=(pl.col('site') == 1) & (c == 'T'), pose_B=(pl.col('site') == 2) & (c == 'T'))
                   for c in ('T', 'CT')])
    joueurs = rating(demo, r).join(b.select('round', 'camp', 'equipe'), on=['round', 'camp'])
    awper = (joueurs.group_by('equipe', 'name').agg(pl.col('awp').sum()).filter(pl.col('awp') > 0)     # celui qui a le plus souvent une AWP
                    .sort('awp', 'name', descending=True).group_by('equipe', maintain_order=True).first()
                    .select('equipe', awper='name'))
    note = (joueurs.join(awper, left_on=['equipe', 'name'], right_on=['equipe', 'awper'])
                   .select('round', 'camp', rating_awp='rating'))
    adr = joueurs.group_by('round', 'camp').agg(adr=pl.col('degats').sum() / 5)
    return (b.join(points_avant(r), on='equipe').join(awper, on='equipe', how='left').join(note, on=['round', 'camp'], how='left')
             .join(adr, on=['round', 'camp'], how='left').with_columns(pl.col('adr').fill_null(0)))


# ---------- Rounds précédents -----------------------------------------------------------------------------------------
def historique(b, moyennes, taux_de={}):
    """Pour chaque équipe : total des numérateurs / total des dénominateurs sur ses rounds PRÉCÉDENTS.
    shift(1) décale d'un round : le round en cours n'est jamais compté."""
    total = lambda x, cle: x.fill_null(0).cum_sum().shift(1).over(cle)
    def taux(num, den, cle):
        return pl.when(total(den, cle) > 0).then(total(num, cle) / total(den, cle))
    c = pl.col
    return b.sort('round').select(
        'round', 'camp', 'awper',
        *[taux(c(x), c(x).is_not_null().cast(pl.Int32), 'equipe').alias(x) for x in moyennes],
        *[taux(c(n), c(d), 'equipe').alias(x) for x, (n, d) in taux_de.items()],
        entry=taux(c('entry'), c('un'), ['equipe', 'mi_temps']),                          # repart de zéro à la mi-temps
        score=c('avant') + total(c('gagne'), 'equipe').fill_null(0),
        momentum=(2 * c('gagne') - 1).ewm_mean(alpha=0.3).shift(1).over('equipe'),        # poids 1 ; 0,7 ; 0,49... en remontant
        preference_A=((total(c('pose_A'), 'equipe').fill_null(0) + 1)
                      / (total(c('pose_A') + c('pose_B'), 'equipe').fill_null(0) + 2)))


def en_colonnes(df, suffixe=''):
    """Deux lignes par round (T et CT) -> une ligne : x devient x_T et x_CT."""
    noms = [x for x in df.columns if x not in ('round', 'camp')]
    T, CT = (df.filter(pl.col('camp') == k).select('round', *[pl.col(x).alias(f'{x}_{k}{suffixe}') for x in noms])
             for k in ('T', 'CT'))
    return T.join(CT, on='round').select('round', *[f'{x}_{k}{suffixe}' for x in noms for k in ('T', 'CT')])


# ---------- Tous les matchs ensemble ----------------------------------------------------------------------------------
def nom_simple(colonne):
    """« Team Spirit » et « Spirit » sont la même équipe, « The MongolZ » et « TheMongolz » aussi."""
    return pl.col(colonne).str.to_lowercase().str.replace_all(r'\b(team|esports?|gaming|clan)\b', '').str.replace_all(r'[^\p{L}\d]', '')


def autres_matchs(t, cle):
    """t : match, cle, num, den. Donne pour chaque match et chaque cle : total des num / total des den sur les AUTRES matchs."""
    t = t.group_by('match', cle).agg(pl.col('num', 'den').sum())
    reste = lambda x: pl.col(x).sum().over(cle) - pl.col(x)
    return t.select('match', cle, valeur=pl.when(reste('den') > 0).then(reste('num') / reste('den')))


def entre_matchs(d, test, carte):
    """d : une ligne par round, tous les matchs. Ajoute ce qui demande plusieurs matchs : `jeu` (train ou test), `defaite_vs_eco`
    et `awper_comp`. test : textes cherchés dans « major/match ». Les matchs de test ne servent jamais à calculer ces variables.
    carte : les colonnes qui désignent une carte."""
    nom = pl.col('major') + '/' + pl.col('match')
    en_test = pl.any_horizontal(pl.lit(False), *[nom.str.contains(x, literal=True) for x in test])
    d = d.with_columns(jeu=pl.when(en_test).then(pl.lit('test')).otherwise(pl.lit('train')), nom_T=nom_simple('equipe_T'), nom_CT=nom_simple('equipe_CT'))
    train = (pl.col('jeu') == 'train').cast(pl.Int32)

    # défaites contre une éco : une ligne par équipe et par round
    eco = pl.concat([d.select('match', equipe=f'nom_{c}', perdu=pl.col('vainqueur') == a,
                              den=pl.col(f'type_achat_{a}').is_in(['full_eco', 'eco']) * train)
                     for c, a in (('T', 'CT'), ('CT', 'T'))])
    eco = autres_matchs(eco.with_columns(num=pl.col('den') * pl.col('perdu')), 'equipe')

    # rating de l'AWPer au dernier round de chacune de ses cartes contre une équipe du top 10 de Valve
    top = pl.read_csv(TOP10).select('major', nom_simple('equipe').alias('adversaire'), top=pl.lit(1))
    fin = d.sort('round').group_by(carte).last()
    note = pl.concat([fin.select('match', 'major', awper=f'awper_{c}', adversaire=f'nom_{a}', train=train,
                                 note=pl.col(f'rating_awp_{c}_prec').cast(pl.Float64))
                      for c, a in (('T', 'CT'), ('CT', 'T'))]).drop_nulls('note').join(top, on=['major', 'adversaire'], how='left')
    note = note.with_columns(den=(pl.col('train') * pl.col('top')).fill_null(0))
    note = autres_matchs(note.with_columns(num=pl.col('den') * pl.col('note')), 'awper')

    for c in ('T', 'CT'):
        d = (d.join(eco.rename({'equipe': f'nom_{c}', 'valeur': f'defaite_vs_eco_{c}'}), on=['match', f'nom_{c}'], how='left')
              .join(note.rename({'awper': f'awper_{c}', 'valeur': 'ref'}), on=['match', f'awper_{c}'], how='left')
              .with_columns((100 * (pl.col(f'rating_awp_{c}_prec').cast(pl.Float64) / pl.col('ref') - 1)).alias(f'awper_comp_{c}'))
              .drop('ref', f'nom_{c}'))
    return d
