"""Une démo -> une table, une ligne par round.

Ce sont les fonctions du notebook notebooks/02_dem_vers_csv.ipynb, où chaque étape est expliquée.
Règle suivie partout : une ligne ne contient que ce que l'on sait avant le résultat du round.
    _prec : rounds précédents de la même équipe, sur cette carte      _30s : le round en cours, 30 s après la fin du freeze time
    rien  : le round en cours, à la fin du freeze time                _T, _CT : l'équipe qui joue ce camp dans ce round
"""
import os
from math import cos, radians, sin
from pathlib import Path

import certifi
import polars as pl

os.environ.setdefault('SSL_CERT_FILE', certifi.where())   # permet à awpy de télécharger ses cartes
from awpy import Demo, NavMesh
from awpy.callouts import Callouts
from awpy.map_control import map_control_at

TOP10 = Path(__file__).resolve().parent / 'donnees_externes' / 'top10_valve.csv'
S = 64                                                    # ticks par seconde

camp = lambda col: pl.col(col).replace_strict({'terrorist': 'T', 'counter-terrorist': 'CT'}, default=None, return_dtype=pl.String)
ADVERSE = pl.col('attacker_side') != pl.col('victim_side')   # faux aussi quand il n'y a pas d'attaquant


# ---------- Ouvrir une démo -------------------------------------------------------------------------------------------
class DemoEnParties:
    """Une carte enregistrée en plusieurs fichiers (…-p1.dem, …-p2.dem), lue comme une seule démo.
    Les ticks repartent de zéro dans chaque fichier : on ajoute 10 millions à ceux du 2e, 20 millions à ceux du 3e..."""
    SAUT = 10_000_000

    def __init__(self, fichiers):
        self.demo = Demo(fichiers)
        self.header = self.demo.header

    def decaler(self, t):
        if 'part' not in t.columns:
            return t
        ticks = pl.col([c for c in t.columns if c.endswith('tick')])
        return t.with_columns(ticks + pl.col('part').cast(pl.Int32) * self.SAUT).drop('part')

    def __getattr__(self, nom):                           # demo.rounds, demo.kills...
        x = getattr(self.demo, nom)
        return self.decaler(x) if isinstance(x, pl.DataFrame) else x

    def snapshots(self, ticks, part=None):
        par_fichier = {}
        for t in [ticks] if isinstance(ticks, int) else ticks:
            par_fichier.setdefault(t // self.SAUT, []).append(t % self.SAUT)
        return pl.concat([self.decaler(self.demo.snapshots(ticks=x, part=p)) for p, x in par_fichier.items()])


def ouvrir(fichiers):
    return Demo(fichiers[0]) if len(fichiers) == 1 else DemoEnParties(fichiers)


# ---------- Rounds ----------------------------------------------------------------------------------------------------
def dans_round(df, r, tick='tick', fin='fin'):
    """Garde les événements entre la fin du freeze time et la fin du round, et leur ajoute `round`."""
    bornes = r.select('round', 'gel', limite=fin).sort('gel')
    return (df.sort(tick).join_asof(bornes, left_on=tick, right_on='gel', strategy='backward')
              .filter(pl.col(tick) <= pl.col('limite')).drop('gel', 'limite'))


def lire_rounds(demo):
    """Une ligne par round : ticks, cibles, équipe de chaque camp, mi-temps."""
    r = (demo.rounds.with_columns(vainqueur=camp('winner_side'))
             .filter(~pl.col('is_knife_round') & pl.col('vainqueur').is_not_null() & pl.col('freeze_end_tick').is_not_null())
             .sort('freeze_end_tick').with_row_index('round', offset=1)
             .select('round', 'round_num', 'vainqueur', gel='freeze_end_tick', fin='end_tick',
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
    pistol = demo.round_economy.filter(pl.col('buy_type') == 'pistol')['round_num'].unique()
    v = pl.col('valeur_equip')
    type_achat = (pl.when(pl.col('round_num').is_in(pistol.implode())).then(pl.lit('pistol'))
                    .when(v < 5000).then(pl.lit('full_eco')).when(v < 10000).then(pl.lit('eco'))
                    .when(v < 20000).then(pl.lit('force')).when(pl.col('awp') == 0).then(pl.lit('buy')).otherwise(pl.lit('full_buy')))
    return e.join(r.select('round', 'round_num'), on='round').with_columns(type_achat=type_achat).drop('round_num')


def flux_argent(demo, r):
    """Dépense pendant l'achat, et gain entre la fin de l'achat et le round suivant."""
    def total(tick):
        t = r.select('round', tick=tick).drop_nulls()
        s = demo.snapshots(ticks=t['tick'].to_list())
        return s.join(t, on='tick').group_by('round', camp=camp('side')).agg(pl.col('money').sum())
    avant, achete, apres = total(pl.col('debut') + 1), total('gel'), total(pl.col('fin_off') - 1)
    return (achete.join(avant, on=['round', 'camp'], how='left', suffix='_avant')
                  .join(apres, on=['round', 'camp'], how='left', suffix='_apres')
                  .select('round', 'camp', depense=pl.col('money_avant') - pl.col('money'), gain=pl.col('money_apres') - pl.col('money')))


# ---------- Grenades --------------------------------------------------------------------------------------------------
def lire_grenades(demo, r, aires, sol):
    """Une ligne par grenade : type, camp, point d'éclatement, ratée ou non, tombée dans une zone déjà tenue ou non."""
    g = (demo.grenades.sort('tick').group_by('entity_id', 'start_tick')
             .agg(pl.col('type').first(), camp('thrower_side').first().alias('camp'), lanceur=pl.col('thrower_steamid').first(),
                  *[pl.col(c).last() for c in ('tick', 'x', 'y', 'z')]))
    g = dans_round(g, r).with_row_index('id')
    de = lambda t: pl.col('type') == t

    # molotov : le feu qu'il a allumé (même lanceur, moins d'une seconde après)
    feu = (g.filter(de('molotov'))
            .join(demo.fires.select('x', 'y', 'z', allume='start_tick', lanceur='thrower_steamid'), on='lanceur')
            .filter((pl.col('allume') - pl.col('tick')).is_between(0, S))
            .select('id', 'allume', *[pl.col(f'{c}_right').alias(f'{c}_feu') for c in 'xyz']))
    g = g.join(feu, on='id', how='left').with_columns(pl.coalesce(f'{c}_feu', c).alias(c) for c in 'xyz')
    dessous = [sol(*p) for p in g.select('x', 'y', 'z').iter_rows()]
    g = g.with_columns(area_id=pl.Series([i for i, _ in dessous], dtype=aires['area_id'].dtype),
                       hauteur=pl.Series([h for _, h in dessous], dtype=pl.Float64))

    # flash : durée du plus long aveuglement, ennemi vivant le plus proche, camp qui tient la zone
    flash = g.filter(de('flashbang'))
    aveugle = (flash.join(demo.blinds.filter(ADVERSE).select('duration', eclat='tick', lanceur='attacker_steamid'), on='lanceur')
                    .filter((pl.col('eclat') - pl.col('tick')).is_between(-2, 16)).group_by('id').agg(aveugle=pl.col('duration').max()))
    vivants = (demo.snapshots(ticks=flash['tick'].unique().to_list()).filter(pl.col('health') > 0)
                   .select('tick', 'x', 'y', 'z', adv=camp('side')))
    distance = sum((pl.col(c) - pl.col(f'{c}_right')) ** 2 for c in 'xyz').sqrt()
    ennemi = flash.join(vivants, on='tick').filter(pl.col('adv') != pl.col('camp')).group_by('id').agg(ennemi=distance.min())
    tenue = flash.select('id', zone_tenue=pl.Series([
        map_control_at(demo, t, method='reachability').filter(pl.col('area_id') == i)['control'][0] == c.lower()
        for t, i, c in flash.select('tick', 'area_id', 'camp').iter_rows()]))
    for t in (aveugle, ennemi, tenue):
        g = g.join(t, on='id', how='left')

    hors_carte = pl.col('hauteur').is_null() | (pl.col('hauteur') > 84)                              # 84 : le nuage ne touche plus le sol
    voulue = pl.len().over('type', *[(pl.col(c) / 200).round() for c in 'xyz']) >= 3                 # même point au moins 3 fois
    a_portee = de('flashbang') & (pl.col('ennemi') < 1000).fill_null(False)
    return g.with_columns(a_portee=a_portee, ratee=pl.when(de('molotov')).then(pl.col('allume').is_null() | hors_carte)
                                                     .when(de('smoke')).then(hors_carte & ~voulue)
                                                     .when(a_portee).then(pl.col('aveugle').fill_null(0) <= 1).otherwise(False))


def compter_grenades(g):
    n = lambda t: (pl.col('type') == t).sum()
    ratees = lambda t: ((pl.col('type') == t) & pl.col('ratee')).sum()
    return g.group_by('round', 'camp').agg(
        grenades=pl.len(), flash=n('flashbang'), smoke=n('smoke'), he=n('he'), molotov=n('molotov'),
        molotov_rates=ratees('molotov'), smoke_ratees=ratees('smoke'), flash_ratees=ratees('flashbang'),
        flash_a_portee=pl.col('a_portee').sum(), flash_tenues=pl.col('zone_tenue').sum())


# ---------- Kills, aveuglements et HP ---------------------------------------------------------------------------------
def combats(demo, r):
    """Kills aux grenades, entry kill, aveuglements et HP 30 s avant la fin, par round et par camp."""
    k = dans_round(demo.kills.filter(ADVERSE), r).with_columns(camp=camp('attacker_side'))
    utilitaire = pl.col('weapon').is_in(['inferno', 'molotov', 'incgrenade', 'hegrenade', 'flashbang', 'smokegrenade', 'decoy'])
    kills = k.group_by('round', 'camp').agg(kills_utilitaires=utilitaire.sum())
    entry = (k.sort('tick').group_by('round').first()                                  # premier kill du round, vengé ou non
              .select('round', 'camp', entry=pl.lit(1), entry_vengees=pl.col('victim_traded').cast(pl.Int32)))

    b = dans_round(demo.blinds, r)
    lancees = b.filter(ADVERSE).group_by('round', camp=camp('attacker_side')).agg(aveuglements=pl.len(), duree=pl.col('duration').sum())
    subies = b.group_by('round', camp=camp('victim_side')).agg(temps_aveugle=pl.col('duration').sum())

    avant = r.select('round', 'vainqueur', 'fin', tick=pl.max_horizontal('gel', pl.col('fin') - 30 * S))
    hp = (demo.snapshots(ticks=avant['tick'].to_list()).join(avant, on='tick')
              .group_by('round', camp=camp('side')).agg(hp=pl.col('health').sum()))
    reste = (demo.snapshots(ticks=r['fin'].to_list()).join(avant.select('round', 'vainqueur', tick='fin'), on='tick')
                 .group_by('round', 'vainqueur', camp=camp('side')).agg(survivants=(pl.col('health') > 0).sum()))
    save = reste.select('round', 'camp', save=(pl.col('camp') != pl.col('vainqueur')) & (pl.col('survivants') > 0))
    t = hp.join(save, on=['round', 'camp'])
    for x in (kills, entry, lancees, subies):
        t = t.join(x, on=['round', 'camp'], how='left')
    return t.with_columns(pl.col('hp') * ~pl.col('save'), sans_save=(~pl.col('save')).cast(pl.Int32))


# ---------- Rating ----------------------------------------------------------------------------------------------------
# % de rounds gagnés par les T selon les joueurs en vie (table publiée par HLTV) : clé = T en vie, colonnes = 5 à 1 CT en vie
GAIN_T = {5: [48.8, 70.2, 89.0, 98.1, 99.9], 4: [31.5, 52.5, 76.9, 94.2, 99.6], 3: [14.3, 30.0, 54.6, 81.9, 97.4],
          2: [3.2, 9.9, 25.8, 54.7, 87.0], 1: [0.2, 0.9, 4.5, 18.9, 55.1]}


def rating(demo, r):
    """Rating 3.0 approché de chaque joueur dans chaque round (coefficients du projet cs2-stats), et dégâts réels."""
    j = (demo.snapshots(ticks=r['gel'].to_list()).join(r.select('round', tick='gel'), on='tick')
             .select('round', 'steamid', 'name', camp=camp('side'), awp=pl.col('primary_weapon') == 'awp'))
    morts = demo.kills.filter(pl.col('victim_side').is_in(['terrorist', 'counter-terrorist']))
    kills = dans_round(morts, r, fin='fin_off').with_columns(adverse=ADVERSE.fill_null(False))
    # dmg_health compte les dégâts au-delà de la vie restante : on plafonne par la vie d'avant le coup
    degats = (dans_round(demo.damages, r, fin='fin_off')
                  .with_columns(vie=pl.col('health_post').shift(1).over('round', 'victim_steamid').fill_null(100))
                  .with_columns(reel=pl.min_horizontal('dmg_health', 'vie'))
                  .filter(ADVERSE).group_by('round', steamid='attacker_steamid').agg(degats=pl.col('reel').sum()))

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


# ---------- Ce que chaque équipe a fait dans chaque round -------------------------------------------------------------
def mesures(demo, r, aires, g):
    """Tout ce que chaque équipe a fait PENDANT chaque round : deux lignes par round (T et CT)."""
    b = pl.concat([r.select('round', 'mi_temps', camp=pl.lit(c), equipe=f'equipe_{c}', un=pl.lit(1), joue_T=pl.lit(int(c == 'T')),
                            gagne=(pl.col('vainqueur') == c).cast(pl.Int32),
                            pose_A=(pl.col('site') == 1) & (c == 'T'), pose_B=(pl.col('site') == 2) & (c == 'T'))
                   for c in ('T', 'CT')])
    zone = r.select('round', camp=pl.lit('T'), zone=pl.Series([                                        # une mesure toutes les 5 s
        pl.Series([zone_T(demo, t, aires) for t in range(gel, fin, 5 * S)]).mean() for gel, fin in r.select('gel', 'fin').iter_rows()]))

    joueurs = rating(demo, r).join(b.select('round', 'camp', 'equipe'), on=['round', 'camp'])
    awper = (joueurs.group_by('equipe', 'name').agg(pl.col('awp').sum()).filter(pl.col('awp') > 0)     # celui qui a le plus souvent une AWP
                    .sort('awp', 'name', descending=True).group_by('equipe', maintain_order=True).first()
                    .select('equipe', awper='name'))
    note = (joueurs.join(awper, left_on=['equipe', 'name'], right_on=['equipe', 'awper'])
                   .select('round', 'camp', rating_awp='rating'))
    adr = joueurs.group_by('round', 'camp').agg(adr=pl.col('degats').sum() / 5)

    b = b.join(awper, on='equipe', how='left')
    for t in (compter_grenades(g), combats(demo, r), flux_argent(demo, r), zone, note, adr):
        b = b.join(t, on=['round', 'camp'], how='left')
    return b.with_columns(pl.exclude('rating_awp', 'awper', 'mi_temps').fill_null(0)).sort('round', 'camp', descending=[False, True])


# ---------- Rounds précédents -----------------------------------------------------------------------------------------
MOYENNES = ['grenades', 'flash', 'smoke', 'he', 'molotov', 'kills_utilitaires', 'aveuglements', 'temps_aveugle',
            'gain', 'rating_awp', 'adr']
TAUX = {'duree_aveuglement': ('duree', 'aveuglements'), 'molotov_rate': ('molotov_rates', 'molotov'),
        'smoke_ratee': ('smoke_ratees', 'smoke'), 'flash_ratee': ('flash_ratees', 'flash_a_portee'),
        'flash_zone_tenue': ('flash_tenues', 'flash'),
        'entry_vengee': ('entry_vengees', 'entry'), 'hp_avant_fin': ('hp', 'sans_save'), 'zone': ('zone', 'joue_T')}


def historique(b):
    """Pour chaque équipe : total des numérateurs / total des dénominateurs sur ses rounds PRÉCÉDENTS.
    shift(1) décale d'un round : le round en cours n'est jamais compté."""
    total = lambda x, cle: x.fill_null(0).cum_sum().shift(1).over(cle)
    def taux(num, den, cle):
        return pl.when(total(den, cle) > 0).then(total(num, cle) / total(den, cle))
    c = pl.col
    return b.sort('round').select(
        'round', 'camp', 'awper',
        *[taux(c(x), c(x).is_not_null().cast(pl.Int32), 'equipe').alias(x) for x in MOYENNES],
        *[taux(c(n), c(d), 'equipe').alias(x) for x, (n, d) in TAUX.items()],
        entry=taux(c('entry'), c('un'), ['equipe', 'mi_temps']),                          # repart de zéro à la mi-temps
        score=total(c('gagne'), 'equipe').fill_null(0),
        momentum=(2 * c('gagne') - 1).ewm_mean(alpha=0.3).shift(1).over('equipe'),        # poids 1 ; 0,7 ; 0,49... en remontant
        preference_A=((total(c('pose_A'), 'equipe').fill_null(0) + 1)
                      / (total(c('pose_A') + c('pose_B'), 'equipe').fill_null(0) + 2)))


def en_colonnes(df, suffixe=''):
    """Deux lignes par round (T et CT) -> une ligne : x devient x_T et x_CT."""
    noms = [x for x in df.columns if x not in ('round', 'camp')]
    T, CT = (df.filter(pl.col('camp') == k).select('round', *[pl.col(x).alias(f'{x}_{k}{suffixe}') for x in noms])
             for k in ('T', 'CT'))
    return T.join(CT, on='round').select('round', *[f'{x}_{k}{suffixe}' for x in noms for k in ('T', 'CT')])


# ---------- Le round à 30 s -------------------------------------------------------------------------------------------
def a_30s(demo, r, aires, sol, g):
    """Le round 30 s après la fin du freeze time. Vide si le round est déjà fini ou la bombe déjà posée."""
    x = r.select('round', 'gel', 'fin', 'pose', t10=pl.col('gel') + 10 * S, t30=pl.col('gel') + 30 * S)
    x = x.filter((pl.col('fin') > pl.col('t30')) & (pl.col('pose').is_null() | (pl.col('pose') > pl.col('t30'))))
    tA, tB = pl.col('vers_A'), pl.col('vers_B')
    temps = aires.select('area_id', 'vers_A', 'vers_B', orientation=(tB - tA) / (tA + tB))             # 1 sur le site A, -1 sur le site B
    pres = lambda t: (-0.5 * (t / 3) ** 2).exp()                                  # 1 sur le site, 0,6 à 3 s de trajet, presque 0 à 9 s

    def placer(df):
        ici = [sol(*p)[0] for p in df.select('x', 'y', 'z').iter_rows()]
        return df.with_columns(area_id=pl.Series(ici, dtype=aires['area_id'].dtype)).join(temps, on='area_id', how='left')

    def vivants(instant):
        s = demo.snapshots(ticks=x[instant].to_list()).filter(pl.col('health') > 0)
        return placer(s.join(x.select('round', tick=instant), on='tick')
                       .select('round', 'steamid', 'x', 'y', 'z', 'has_bomb', 'equipment_value',
                               vie=pl.col('health') / 100, camp=camp('side')))

    v, T, CT = vivants('t30'), pl.col('camp') == 'T', pl.col('camp') == 'CT'
    signe = pl.when(T).then(1).otherwise(-1)
    materiel = lambda c: (pl.col('equipment_value') * pl.col('vie')).filter(c).sum() + 500
    photo = v.group_by('round').agg(
        pv_T=100 * pl.col('vie').filter(T).sum(), pv_CT=100 * pl.col('vie').filter(CT).sum(),
        avantage_numerique=signe.sum(), avantage_materiel=(materiel(T) / materiel(CT)).log(),
        orientation_T=pl.col('orientation').filter(T).mean(), orientation_CT=pl.col('orientation').filter(CT).mean(),
        presence_A=(signe * pl.col('vie') * pres(tA)).sum(), presence_B=(signe * pl.col('vie') * pres(tB)).sum())

    # bombe : son porteur, sinon l'endroit où elle est tombée en dernier
    avant_30s = lambda df: df.join(x.select('round', 't30'), on='round').filter(pl.col('tick') <= pl.col('t30'))
    au_sol = avant_30s(dans_round(demo.bomb.filter(pl.col('event') == 'drop'), r)).sort('tick')
    au_sol = placer(au_sol.group_by('round').agg(pl.col('x', 'y', 'z').last())).select('round', au_sol='orientation')
    bombe = v.filter('has_bomb').group_by('round').agg(porteur=pl.col('orientation').first())
    rotation = (v.filter(CT).join(vivants('t10'), on=['round', 'steamid'], suffix='_10').group_by('round')
                 .agg(rotation_CT=(pl.col('orientation') - pl.col('orientation_10')).mean()))
    lancees = (avant_30s(g.filter(pl.col('camp') == 'T')).join(temps, on='area_id')
                .group_by('round').agg(pression_grenades_T=(pres(tA) - pres(tB)).sum()))
    tenue = x.select('round', zone_T=pl.Series([zone_T(demo, t, aires) for t in x['t30']]))

    for t in (bombe, au_sol, rotation, lancees, tenue):
        photo = photo.join(t, on='round', how='left')
    photo = photo.with_columns(pl.col('pression_grenades_T').fill_null(0), orientation_bombe=pl.coalesce('porteur', 'au_sol'))
    indice = pl.mean_horizontal('orientation_T', 'orientation_bombe', (pl.col('presence_A') - pl.col('presence_B')).tanh(),
                                pl.col('pression_grenades_T').tanh())
    return (photo.with_columns(indice_attaque_A=indice).drop('porteur', 'au_sol')
                 .select('round', pl.exclude('round').name.suffix('_30s')))


# ---------- De la démo à la table -------------------------------------------------------------------------------------
def table_rounds(demo, match, major):
    """Une démo -> une table, une ligne par round. `match` : le nom de la rencontre, le même pour toutes ses cartes."""
    r = lire_rounds(demo)
    aires, sol = lire_carte(demo, r)
    r = completer_sites(r, aires, sol)
    g = lire_grenades(demo, r, aires, sol)
    h, e = historique(mesures(demo, r, aires, g)), economie(demo, r)
    achats = e.select('round', 'camp', 'type_achat').join(flux_argent(demo, r).drop('gain'), on=['round', 'camp'])
    contexte = en_colonnes(h.select('round', 'camp', 'awper', 'score', 'momentum', 'preference_A'))

    cibles = r.select('round', 'equipe_T', 'equipe_CT').join(contexte.select('round', 'awper_T', 'awper_CT'), on='round')
    cibles = cibles.join(r.select('round', 'vainqueur', 'site'), on='round')
    partie1 = en_colonnes(achats).join(
        en_colonnes(h.drop('awper', 'score', 'momentum', 'preference_A', 'adr'), '_prec').drop('zone_CT_prec'), on='round')
    partie2 = en_colonnes(e.drop('type_achat')).drop('kits_T')
    partie3 = contexte.select('round', 'momentum_T', 'preference_A_T', ecart_score=pl.col('score_T') - pl.col('score_CT'))
    partie3 = partie3.join(en_colonnes(h.select('round', 'camp', 'adr'), '_prec'), on='round')

    t = cibles
    for morceau in (partie1, partie2, partie3, a_30s(demo, r, aires, sol, g)):
        t = t.join(morceau, on='round', how='left')
    valeur = lambda c: pl.col(f'valeur_equip_{c}') + 1000
    t = t.with_columns(log_ratio_equip=(valeur('T') / valeur('CT')).log()).sort('round')
    t = t.select(pl.lit(match).alias('match'), pl.lit(major).alias('major'), pl.lit(demo.header['map_name']).alias('carte'), pl.all())
    return t.with_columns(pl.col(pl.Float32, pl.Float64).round(4))


# ---------- Tous les matchs ensemble ----------------------------------------------------------------------------------
def autres_matchs(t, cle):
    """t : match, cle, num, den. Donne pour chaque match et chaque cle : total des num / total des den sur les AUTRES matchs."""
    t = t.group_by('match', cle).agg(pl.col('num', 'den').sum())
    reste = lambda x: pl.col(x).sum().over(cle) - pl.col(x)
    return t.select('match', cle, valeur=pl.when(reste('den') > 0).then(reste('num') / reste('den')))


def assembler(fichiers, test=()):
    """Réunit les CSV et ajoute ce qui demande plusieurs matchs : `jeu` (train ou test), `defaite_vs_eco` et `awper_comp`.
    test : textes cherchés dans « major/match ». Les matchs de test ne servent jamais à calculer ces deux variables."""
    d = pl.concat([pl.read_csv(f, infer_schema=False) for f in fichiers])                  # tout en texte, puis types déduits sur l'ensemble
    d = pl.read_csv(d.write_csv().encode(), infer_schema_length=None)
    d = d.unique([x for x in d.columns if x not in ('match', 'major')], maintain_order=True)     # même démo donnée deux fois

    def simple(nom):                                                                       # « Team Spirit » = « Spirit »
        return pl.col(nom).str.to_lowercase().str.replace_all(r'\b(team|esports?|gaming|clan)\b', '').str.strip_chars()
    nom = pl.col('major') + '/' + pl.col('match')
    en_test = pl.any_horizontal(pl.lit(False), *[nom.str.contains(x, literal=True) for x in test])
    d = d.with_columns(jeu=pl.when(en_test).then(pl.lit('test')).otherwise(pl.lit('train')), nom_T=simple('equipe_T'), nom_CT=simple('equipe_CT'))
    train = (pl.col('jeu') == 'train').cast(pl.Int32)

    # défaites contre une éco : une ligne par équipe et par round
    eco = pl.concat([d.select('match', equipe=f'nom_{c}', perdu=pl.col('vainqueur') == a,
                              den=pl.col(f'type_achat_{a}').is_in(['full_eco', 'eco']) * train)
                     for c, a in (('T', 'CT'), ('CT', 'T'))])
    eco = autres_matchs(eco.with_columns(num=pl.col('den') * pl.col('perdu')), 'equipe')

    # rating de l'AWPer au dernier round de chacune de ses cartes contre une équipe du top 10 de Valve
    top = pl.read_csv(TOP10).select('major', simple('equipe').alias('adversaire'), top=pl.lit(1))
    fin = d.sort('round').group_by('match', 'carte').last()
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
    nouvelles = [f'{x}_{c}' for x in ('defaite_vs_eco', 'awper_comp') for c in ('T', 'CT')]
    d = d.select('match', 'major', 'jeu', pl.exclude('match', 'major', 'jeu', *nouvelles), *nouvelles)
    return d.with_columns(pl.col(pl.Float64).round(4)).sort('match', 'carte', 'round')
