"""Une démo -> une table temporelle : une ligne toutes les `pas` secondes de chaque round.

Règle suivie partout : la ligne `seconde` ne contient que ce qui est déjà connu à cet instant.
    _T, _CT : l'équipe qui joue ce camp dans ce round      _prec : ses rounds précédents, sur cette carte
La définition de chaque colonne est dans VARIABLES.md. La lecture de la démo est dans commun/calculs.py.
"""
import numpy as np
import polars as pl

import calculs
from calculs import ADVERSE, S, UTILITAIRES, camp, dans_round, en_colonnes

RECENT = 5             # s : recul des kills et dégâts récents, et de l'approche des sites
ROTATION = 10          # s : recul de la rotation des CT
PRES_SITE = 5          # s de trajet : un joueur plus proche est « près du site »
PRES_BOMBE = 1000      # unités : un joueur plus proche est « près de la bombe »
LIGNE = ['round', 'seconde']
col, CAMPS = pl.col, ('T', 'CT')
proximite = lambda s: (-0.5 * (col(f'vers_{s}').fill_null(999) / 3) ** 2).exp()     # 1 sur le site, 0,6 à 3 s de trajet, presque 0 à 9 s


# ---------- Les lignes ------------------------------------------------------------------------------------------------
def faire_grille(r, pas):
    """Une ligne toutes les `pas` secondes, de la fin du freeze time (seconde 0) à la fin du round, exclue."""
    g = r.select('round', 'debut', 'gel', 'pose', tick=pl.int_ranges('gel', 'fin', pas * S)).explode('tick').drop_nulls('tick')
    posee = (col('pose') <= col('tick')).fill_null(False)
    g = g.with_columns(col('tick').cast(pl.Int64), seconde=(col('tick') - col('gel')) // S, bombe_posee=posee.cast(pl.Int8),
                       avant_pose=(~posee).cast(pl.Int8),
                       temps_depuis_pose=pl.when(posee).then((col('tick') - col('pose')) / S).otherwise(0.0))
    return g.with_columns(temps_restant=pl.when(posee).then(40 - col('temps_depuis_pose')).otherwise(115 - col('seconde')).clip(0))


# ---------- Les joueurs -----------------------------------------------------------------------------------------------
def projeter(points, aires, paquet=1000):
    """Donne à chaque point (x, y, z) les valeurs de l'aire de marche la plus proche, et son orientation : +1 sur A, -1 sur B."""
    echelle = np.array([1, 1, 3])                                              # un écart de hauteur compte triple : c'est un autre étage
    p = points.select(col('x', 'y', 'z').fill_null(0).cast(pl.Float64)).to_numpy() * echelle
    centres = aires.select(col('x', 'y', 'z').cast(pl.Float64)).to_numpy() * echelle
    proche = [((p[i:i + paquet, None] - centres) ** 2).sum(2).argmin(1) for i in range(0, len(p), paquet)]
    trouvees = aires.select('vers_A', 'vers_B', 'moitie_CT')[np.concatenate(proche) if proche else []]
    A, B = col('vers_A'), col('vers_B')
    return points.hstack(trouvees).with_columns(orientation=pl.when(A + B > 0).then((B - A) / (A + B)).otherwise(0.0))


def lire_joueurs(demo, g, aires):
    """Les joueurs en vie à chaque ligne, avec leur position 1, 5 et 10 s plus tôt dans le même round."""
    ticks = pl.concat([g.select('gel', tick=col('tick') - s * S) for s in (0, 1, RECENT, ROTATION)]).filter(col('tick') >= col('gel'))
    j = (demo.snapshots(ticks=ticks['tick'].unique().sort().to_list())
             .with_columns(col('tick').cast(pl.Int64), camp=camp('side')).filter(col('camp').is_not_null() & (col('health') > 0)))
    j = projeter(j, aires)
    eclairs = demo.blinds.sort('tick').select(col('tick').cast(pl.Int64), steamid='victim_steamid',                # `is_blinded` est toujours faux
                                              aveugle_jusqua=(col('tick') + col('duration') * S).cum_max().over('victim_steamid'))
    j = (j.sort('tick').join_asof(eclairs, on='tick', by='steamid', strategy='backward', check_sortedness=False)
          .with_columns(aveugle=(col('aveugle_jusqua') > col('tick')).fill_null(False)))
    plus_tot = lambda s, **colonnes: j.select('steamid', tick=col('tick') + s * S, **colonnes)
    return (g.select('round', 'seconde', 'tick').join(j, on='tick')
             .join(plus_tot(1, x_avant='x', y_avant='y'), on=['steamid', 'tick'], how='left')
             .join(plus_tot(RECENT, A_avant='vers_A', B_avant='vers_B'), on=['steamid', 'tick'], how='left')
             .join(plus_tot(ROTATION, orientation_avant='orientation'), on=['steamid', 'tick'], how='left'))


def etat_des_camps(j):
    """Ce que les joueurs en vie ont, où ils sont et où ils vont : une table par camp."""
    vie, arme = col('health') / 100, col('primary_weapon')
    au_centre = ((col('x') - col('x').mean()) ** 2 + (col('y') - col('y').mean()) ** 2).sqrt()
    parcouru = ((col('x') - col('x_avant')) ** 2 + (col('y') - col('y_avant')) ** 2).sqrt()          # en 1 s ; `velocity` manque dans les vieilles démos
    mesures = dict(
        vivants=pl.len(), pv=col('health').sum(), armure_vivants=col('armor').sum(), casques_vivants=col('has_helmet').sum(),
        kits_vivants=col('has_defuser').sum(), armes_principales=arme.is_not_null().sum(), awp_vivants=(arme == 'awp').sum(),
        equip_vivants=col('equipment_value').sum(), materiel=(col('equipment_value') * vie).sum(),
        util_restant=pl.sum_horizontal('flashbangs', 'smoke_grenades', 'he_grenades', 'fire_grenades').sum(),
        aveugles=col('aveugle').sum(), desamorce=col('is_defusing').any(), en_moitie_CT=col('moitie_CT').sum(),
        orientation=col('orientation').mean(), poids_A=(vie * proximite('A')).sum(), poids_B=(vie * proximite('B')).sum(),
        pres_A=(col('vers_A') < PRES_SITE).sum(), pres_B=(col('vers_B') < PRES_SITE).sum(), pres_bombe=(col('a_la_bombe') < PRES_BOMBE).sum(),
        dispersion=au_centre.mean(), vitesse=parcouru.mean(), part_marche=col('is_walking').mean(),
        approche_A=(col('A_avant') - col('vers_A')).mean(), approche_B=(col('B_avant') - col('vers_B')).mean(),
        rotation=(col('orientation') - col('orientation_avant')).mean())
    for c in CAMPS:
        yield j.filter(col('camp') == c).group_by(LIGNE).agg(**{f'{x}_{c}': calcul for x, calcul in mesures.items()})


# ---------- La bombe --------------------------------------------------------------------------------------------------
def lire_bombe(demo, r, g, j, aires):
    """Où est la bombe à chaque ligne : là où elle est posée, sinon sur son porteur, sinon là où elle est tombée."""
    pose = r.select('round', *[col('lieu_pose').list.get(i).alias(f'{c}_pose') for i, c in enumerate('xyz')])
    porteur = j.filter('has_bomb').group_by(LIGNE).agg(col(c).first().alias(f'{c}_porteur') for c in 'xyz')
    chute = demo.bomb.filter(col('event') == 'drop').select(col('tick').cast(pl.Int64), tombee='tick', *[col(c).alias(f'{c}_chute') for c in 'xyz'])
    equipe_T = j.filter(col('camp') == 'T').group_by(LIGNE).agg(col(c).mean().alias(f'{c}_T') for c in 'xyz')
    b = (g.join(pose, on='round', how='left').join(porteur, on=LIGNE, how='left').join(equipe_T, on=LIGNE, how='left').sort('tick')
          .join_asof(chute.sort('tick'), on='tick', strategy='backward'))
    posee, au_sol = col('bombe_posee') == 1, col('tombee') >= col('debut')     # la dernière chute peut dater d'un round précédent
    b = b.with_columns(pl.when(posee).then(f'{c}_pose').otherwise(pl.coalesce(f'{c}_porteur', pl.when(au_sol).then(f'{c}_chute'), f'{c}_T')).alias(c)
                       for c in 'xyz')
    b = b.with_columns(bombe_au_sol=(~posee & col('x_porteur').is_null()).cast(pl.Int8)).select(*LIGNE, 'bombe_posee', 'bombe_au_sol', 'x', 'y', 'z')
    return projeter(b, aires).select(*LIGNE, 'bombe_au_sol', 'x', 'y', 'z', orientation_bombe='orientation',
                                     dist_bombe_site=pl.when(col('bombe_posee') == 0).then(pl.min_horizontal('vers_A', 'vers_B')).otherwise(0.0))


# ---------- Les événements du round -----------------------------------------------------------------------------------
def lire_evenements(demo, r, aires):
    """Tout ce qui se compte pendant un round : une ligne par événement, une colonne par compteur."""
    def compter(df, nom, valeur=pl.lit(1)):
        return df.select('round', col('tick').cast(pl.Int64), *[pl.when(col('camp') == c).then(valeur).otherwise(0).alias(f'{nom}_{c}') for c in CAMPS])
    coups, kills, aveugles = [t.with_columns(camp=camp('attacker_side')) for t in (
        calculs.degats_reels(demo, r), dans_round(demo.kills.filter(ADVERSE), r), dans_round(demo.blinds.filter(ADVERSE), r))]
    vols = demo.grenades.sort('tick').group_by('entity_id', 'start_tick').agg(
        col('type').first(), camp('thrower_side').first().alias('camp'), *[col(c).last() for c in ('tick', 'x', 'y', 'z')])
    lancers = dans_round(vols.drop('tick').rename({'start_tick': 'tick'}), r)
    eclats_T = projeter(dans_round(vols.filter(col('camp') == 'T'), r), aires)
    return pl.concat([
        compter(coups, 'degats_cumules', col('reel')), compter(kills, 'kills_cumules'),
        compter(kills.filter('is_trade'), 'trades'), compter(kills.filter(col('weapon').is_in(UTILITAIRES)), 'kills_utilitaires'),
        *[compter(lancers.filter(col('type') == t), nom) for t, nom in (
            ('flashbang', 'flash_lancees'), ('smoke', 'smoke_lancees'), ('he', 'he_lancees'), ('molotov', 'molotov_lances'))],
        compter(aveugles, 'aveuglements'),
        eclats_T.select('round', col('tick').cast(pl.Int64), pression_grenades_T=proximite('A') - proximite('B')),
    ], how='diagonal_relaxed').fill_null(0)


def cumuler(g, evenements):
    """Le total de chaque compteur, du début du round jusqu'à chaque ligne de g."""
    noms = [x for x in evenements.columns if x not in ('round', 'tick')]
    totaux = (evenements.group_by('round', 'tick').agg(col(noms).sum()).sort('round', 'tick')
                        .with_columns(col(noms).cum_sum().over('round')).sort('tick'))
    return (g.select('round', 'seconde', 'tick').sort('tick').join_asof(totaux, on='tick', by='round', strategy='backward', check_sortedness=False)
             .select(*LIGNE, col(noms).fill_null(0)))


def premier_kill(demo, r, g):
    """Qui a fait le premier kill, et s'il a déjà été vengé. Donne aussi le temps écoulé depuis le dernier dégât."""
    kills = dans_round(demo.kills.filter(ADVERSE), r).sort('tick')
    premier = kills.group_by('round').agg(tue='tick', mort='victim_steamid', camp=camp('attacker_side')).with_columns(
        col('tue', 'mort', 'camp').list.first())
    venge = (kills.filter('is_trade').join(premier, left_on=['round', 'traded_steamid', 'traded_death_tick'], right_on=['round', 'mort', 'tue'])
                  .group_by('round').agg(venge=col('tick').min()))
    coups = calculs.degats_reels(demo, r).select('round', col('tick').cast(pl.Int64), coup='tick').sort('tick')
    fait = (col('tue') <= col('tick')).fill_null(False)
    return (g.select('round', 'seconde', 'tick').join(premier, on='round', how='left').join(venge, on='round', how='left').sort('tick')
             .join_asof(coups, on='tick', by='round', strategy='backward', check_sortedness=False)
             .select(*LIGNE, premier_kill=pl.when(fait).then(pl.when(col('camp') == 'T').then(1).otherwise(-1)).otherwise(0),
                     premier_kill_venge=(col('venge') <= col('tick')).fill_null(False).cast(pl.Int8),
                     calme_depuis=pl.coalesce((col('tick') - col('coup')) / S, col('seconde'))))


def actifs(g, r, effets, aires, nom):
    """Fumées ou feux présents à chaque ligne, pondérés par leur proximité de chaque site."""
    e = projeter(dans_round(effets.with_columns(tick='start_tick'), r), aires)
    e = e.select('round', 'start_tick', 'end_tick', A=proximite('A'), B=proximite('B'))
    return (g.select('round', 'seconde', 'tick').join(e, on='round').filter((col('start_tick') <= col('tick')) & (col('tick') < col('end_tick')))
             .group_by(LIGNE).agg(col(s).sum().alias(f'{nom}_{s}') for s in 'AB'))


# ---------- Avant le round --------------------------------------------------------------------------------------------
def contexte(demo, r):
    """Ce que l'on sait dès la seconde 0 : achats, score et rounds précédents. Une ligne par round."""
    achats = calculs.economie(demo, r).select('round', 'camp', 'type_achat', valeur_equip_debut='valeur_equip', argent_debut='argent')
    entry = (dans_round(demo.kills.filter(ADVERSE), r).sort('tick').group_by('round').first()
                 .select('round', camp=camp('attacker_side'), entry=pl.lit(1)))
    b = calculs.equipes_par_round(demo, r).join(entry, on=['round', 'camp'], how='left').with_columns(col('entry').fill_null(0))
    h = calculs.historique(b, ['rating_awp', 'adr'])
    valeur = lambda c: col(f'valeur_equip_debut_{c}') + 1000
    joues = col('score_T') + col('score_CT')
    objectif = pl.when(joues < 24).then(13).otherwise(16 + 3 * ((joues - 24) // 6))              # 13 rounds gagnants, puis prolongations de 6 rounds
    return (r.select('round', 'equipe_T', 'equipe_CT', 'vainqueur', 'site', T_gagne=(col('vainqueur') == 'T').cast(pl.Int8))
             .join(en_colonnes(achats), on='round')
             .join(en_colonnes(h.select('round', 'camp', 'awper', 'score', 'momentum', 'preference_A')), on='round')
             .join(en_colonnes(h.select('round', 'camp', 'entry', 'adr', 'rating_awp'), '_prec'), on='round')
             .with_columns(log_ratio_equip=(valeur('T') / valeur('CT')).log(), ecart_score=col('score_T') - col('score_CT'),
                           rounds_manquants_T=objectif - col('score_T'), rounds_manquants_CT=objectif - col('score_CT')))


# ---------- De la démo à la table -------------------------------------------------------------------------------------
deux = lambda *noms: [f'{x}_{c}' for x in noms for c in CAMPS]
COLONNES = [
    # repères, cibles et masque
    'match', 'major', 'numero_carte', 'carte', 'round', 'seconde', *deux('equipe', 'awper'), 'vainqueur', 'T_gagne', 'site', 'avant_pose',
    # temps et bombe
    'temps_restant', 'bombe_posee', 'temps_depuis_pose', 'bombe_au_sol', 'orientation_bombe', 'dist_bombe_site', *deux('pres_bombe'), 'en_desamorcage',
    # joueurs en vie
    *deux('vivants'), 'avantage_numerique', *deux('pv', 'armure_vivants', 'casques_vivants'), 'kits_vivants_CT',
    *deux('armes_principales', 'awp_vivants', 'equip_vivants', 'niveau_equip'), 'avantage_materiel', *deux('util_restant', 'aveugles'),
    # positions et déplacements
    *deux('orientation'), 'presence_A', 'presence_B', *deux('pres_A', 'pres_B'), 'zone_T', 'T_en_moitie_CT', *deux('dispersion'),
    'vitesse_T', 'part_marche_T', 'approche_A_T', 'approche_B_T', 'rotation_CT',
    # événements du round jusqu'ici
    'premier_kill', 'premier_kill_venge', *deux('kills_cumules', 'kills_recents', 'trades', 'kills_utilitaires', 'degats_cumules', 'degats_recents'),
    'calme_depuis', *deux('flash_lancees', 'smoke_lancees', 'he_lancees', 'molotov_lances', 'aveuglements'),
    'fumees_actives_A', 'fumees_actives_B', 'feux_actifs_A', 'feux_actifs_B', 'pression_grenades_T', 'indice_attaque_A',
    # avant le round
    *deux('type_achat', 'valeur_equip_debut', 'argent_debut'), 'log_ratio_equip', 'ecart_score', *deux('rounds_manquants'), 'momentum_T',
    'preference_A_T', 'entry_T_prec', 'adr_T_prec', 'adr_CT_prec', 'rating_awp_T_prec', 'rating_awp_CT_prec']
SUIVIES = [*deux('orientation'), 'orientation_bombe', 'dist_bombe_site']       # si plus personne ne la donne, on garde la dernière valeur


def table_temporelle(demo, match, major, numero_carte=1, pas=5):
    """Une démo -> une table, une ligne toutes les `pas` secondes de round. numero_carte : 1 pour la première carte du match."""
    r = calculs.lire_rounds(demo).filter(col('fin') > col('gel'))
    aires, sol = calculs.lire_carte(demo, r)
    r = calculs.completer_sites(r, aires, sol)
    g = faire_grille(r, pas)
    j = lire_joueurs(demo, g, aires)
    bombe = lire_bombe(demo, r, g, j, aires)
    ecart = sum((col(c) - col(f'{c}_bombe')) ** 2 for c in 'xyz').sqrt()
    j = j.join(bombe.select(*LIGNE, *[col(c).alias(f'{c}_bombe') for c in 'xyz']), on=LIGNE, how='left').with_columns(a_la_bombe=ecart)
    evenements = lire_evenements(demo, r, aires)
    cumuls = cumuler(g, evenements)
    avant = cumuler(g.with_columns(tick=col('tick') - RECENT * S), evenements)                  # les mêmes totaux, 5 s plus tôt

    t = g
    for morceau in (*etat_des_camps(j), bombe.drop('x', 'y', 'z'), cumuls,
                    avant.select(*LIGNE, *[col(f'{x}_{c}').alias(f'{x}_avant_{c}') for x in ('kills_cumules', 'degats_cumules') for c in CAMPS]),
                    premier_kill(demo, r, g), actifs(g, r, demo.smokes.filter(col('thrower_side') == 'terrorist'), aires, 'fumees_actives'),
                    actifs(g, r, demo.fires, aires, 'feux_actifs'),
                    g.select(*LIGNE, zone_T=pl.Series([calculs.zone_T(demo, tick, aires) for tick in g['tick']], dtype=pl.Float64))):
        t = t.join(morceau, on=LIGNE, how='left')
    t = t.join(contexte(demo, r), on='round').sort(LIGNE)
    du_contexte = ['awper_T', 'awper_CT', *[x for x in t.columns if x.endswith('_prec')], 'momentum_T', 'momentum_CT', 'pose']      # vides : pas d'historique
    t = t.with_columns(col(SUIVIES).forward_fill().over('round')).with_columns(pl.exclude(du_contexte).fill_null(0))

    pistol = col('type_achat_T') == 'pistol'
    niveau = lambda c: pl.when(pistol).then(pl.lit('pistol')).otherwise(calculs.niveau_achat(col(f'equip_vivants_{c}'), col(f'awp_vivants_{c}')))
    t = t.with_columns(
        avantage_numerique=col('vivants_T').cast(pl.Int32) - col('vivants_CT').cast(pl.Int32), niveau_equip_T=niveau('T'), niveau_equip_CT=niveau('CT'),
        avantage_materiel=((col('materiel_T') + 500) / (col('materiel_CT') + 500)).log(), T_en_moitie_CT='en_moitie_CT_T',
        presence_A=col('poids_A_T') - col('poids_A_CT'), presence_B=col('poids_B_T') - col('poids_B_CT'),
        en_desamorcage=col('desamorce_CT').cast(pl.Int8), rotation_CT='rotation_CT',
        **{f'{x}_recents_{c}': col(f'{x}_cumules_{c}') - col(f'{x}_cumules_avant_{c}') for x in ('kills', 'degats') for c in CAMPS})
    t = t.with_columns(indice_attaque_A=pl.mean_horizontal('orientation_T', 'orientation_bombe', (col('presence_A') - col('presence_B')).tanh(),
                                                           col('pression_grenades_T').tanh()))
    t = t.with_columns(match=pl.lit(match), major=pl.lit(major), numero_carte=pl.lit(numero_carte), carte=pl.lit(demo.header['map_name']))
    return t.select(COLONNES).with_columns(col(pl.Float32, pl.Float64).round(4))


# ---------- Tous les matchs ensemble ----------------------------------------------------------------------------------
CARTE = ['match', 'numero_carte', 'carte']


def assembler(fichiers, test=()):
    """Réunit les tables des matchs et ajoute `jeu`, `defaite_vs_eco_*` et `awper_comp_*`, calculés sur une ligne par round."""
    d = pl.concat([pl.read_parquet(f) for f in fichiers], how='vertical_relaxed')
    empreinte = pl.struct(pl.exclude('match', 'major', 'numero_carte')).hash().sum()                # une démo donnée deux fois : mêmes lignes
    d = d.join(d.group_by(CARTE, maintain_order=True).agg(empreinte=empreinte).unique('empreinte', keep='first'), on=CARTE, how='semi')
    rounds = calculs.entre_matchs(d.filter(col('seconde') == 0), test, CARTE)
    nouvelles = deux('defaite_vs_eco', 'awper_comp')
    d = d.join(rounds.select(*CARTE, 'round', 'jeu', col(nouvelles).round(4)), on=[*CARTE, 'round'])
    return d.select('match', 'major', 'jeu', pl.exclude('match', 'major', 'jeu', *nouvelles), *nouvelles).sort(*CARTE, 'round', 'seconde')
