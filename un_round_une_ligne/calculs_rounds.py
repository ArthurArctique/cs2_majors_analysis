"""Une démo -> une table, une ligne par round.

Ce sont les fonctions du notebook 02_dem_vers_csv.ipynb, où chaque étape est expliquée. La lecture de la démo est dans commun/calculs.py.
Règle suivie partout : une ligne ne contient que ce que l'on sait au début du round (fin du freeze time).
    _prec : rounds précédents de la même équipe, sur cette carte      _T, _CT : l'équipe qui joue ce camp dans ce round
    rien  : le round en cours, à la fin du freeze time
"""
import polars as pl
from awpy.map_control import map_control_at

from calculs import (ADVERSE, S, UTILITAIRES, camp, completer_sites, dans_round, economie, en_colonnes, entre_matchs, equipes_par_round, historique,
                     lire_carte, lire_rounds, zone_T)


# ---------- Argent ----------------------------------------------------------------------------------------------------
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
    kills = k.group_by('round', 'camp').agg(kills_utilitaires=pl.col('weapon').is_in(UTILITAIRES).sum())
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


# ---------- Ce que chaque équipe a fait dans chaque round -------------------------------------------------------------
def mesures(demo, r, aires, g):
    """Tout ce que chaque équipe a fait PENDANT chaque round : deux lignes par round (T et CT)."""
    b = equipes_par_round(demo, r)
    zone = r.select('round', camp=pl.lit('T'), zone=pl.Series([                                        # une mesure toutes les 5 s
        pl.Series([zone_T(demo, t, aires) for t in range(gel, fin, 5 * S)]).mean() for gel, fin in r.select('gel', 'fin').iter_rows()]))
    for t in (compter_grenades(g), combats(demo, r), flux_argent(demo, r), zone):
        b = b.join(t, on=['round', 'camp'], how='left')
    return b.with_columns(pl.exclude('rating_awp', 'awper', 'mi_temps').fill_null(0)).sort('round', 'camp', descending=[False, True])


# ---------- Rounds précédents -----------------------------------------------------------------------------------------
MOYENNES = ['grenades', 'flash', 'smoke', 'he', 'molotov', 'kills_utilitaires', 'aveuglements', 'temps_aveugle',
            'gain', 'rating_awp', 'adr']
TAUX = {'duree_aveuglement': ('duree', 'aveuglements'), 'molotov_rate': ('molotov_rates', 'molotov'),
        'smoke_ratee': ('smoke_ratees', 'smoke'), 'flash_ratee': ('flash_ratees', 'flash_a_portee'),
        'flash_zone_tenue': ('flash_tenues', 'flash'),
        'entry_vengee': ('entry_vengees', 'entry'), 'hp_avant_fin': ('hp', 'sans_save'), 'zone': ('zone', 'joue_T')}


# ---------- De la démo à la table -------------------------------------------------------------------------------------
def table_rounds(demo, match, major):
    """Une démo -> une table, une ligne par round. `match` : le nom de la rencontre, le même pour toutes ses cartes."""
    r = lire_rounds(demo)
    aires, sol = lire_carte(demo, r)
    r = completer_sites(r, aires, sol)
    g = lire_grenades(demo, r, aires, sol)
    h, e = historique(mesures(demo, r, aires, g), MOYENNES, TAUX), economie(demo, r)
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
    for morceau in (partie1, partie2, partie3):
        t = t.join(morceau, on='round', how='left')
    valeur = lambda c: pl.col(f'valeur_equip_{c}') + 1000
    t = t.with_columns(log_ratio_equip=(valeur('T') / valeur('CT')).log()).sort('round')
    t = t.select(pl.lit(match).alias('match'), pl.lit(major).alias('major'), pl.lit(demo.header['map_name']).alias('carte'), pl.all())
    return t.with_columns(pl.col(pl.Float32, pl.Float64).round(4))


# ---------- Tous les matchs ensemble ----------------------------------------------------------------------------------
def assembler(fichiers, test=()):
    """Réunit les CSV et ajoute ce qui demande plusieurs matchs : `jeu` (train ou test), `defaite_vs_eco` et `awper_comp`.
    test : textes cherchés dans « major/match ». Les matchs de test ne servent jamais à calculer ces deux variables."""
    d = pl.concat([pl.read_csv(f, infer_schema=False) for f in fichiers])                  # tout en texte, puis types déduits sur l'ensemble
    d = pl.read_csv(d.write_csv().encode(), infer_schema_length=None)
    d = d.unique([x for x in d.columns if x not in ('match', 'major')], maintain_order=True)     # même démo donnée deux fois
    d = entre_matchs(d, test, carte=['match', 'carte'])
    nouvelles = [f'{x}_{c}' for x in ('defaite_vs_eco', 'awper_comp') for c in ('T', 'CT')]
    d = d.select('match', 'major', 'jeu', pl.exclude('match', 'major', 'jeu', *nouvelles), *nouvelles)
    return d.with_columns(pl.col(pl.Float64).round(4)).sort('match', 'carte', 'round')
