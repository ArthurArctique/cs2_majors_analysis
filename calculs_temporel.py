"""Une démo CS2 -> une table temporelle, une ligne par seconde de round.

Chaque ligne représente l'état du round à la seconde `seconde` (tick `gel + seconde * S`),
de la fin du freeze time (`seconde = 0`) jusqu'à `end_tick`.

Règle anti-fuite : à l'instant `tick`, aucune variable explicative n'utilise d'événement
postérieur à `tick`. Les bilans de round entier ne sont calculés que sur les rounds précédents (`_prec`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

import calculs
from calculs import ADVERSE, S, camp, completer_sites, dans_round, economie, lire_carte, lire_rounds, ouvrir, rating

COLONNES_META = ['match', 'major', 'jeu', 'carte', 'round', 'seconde', 'equipe_T', 'equipe_CT', 'awper_T', 'awper_CT']
COLONNES_CIBLES = ['vainqueur', 'T_gagne', 'site']
COLONNES_MASQUES = ['avant_pose']


# ---------- Projection vectorisée sur les aires NavMesh ---------------------------------------------------------------
def projeter_aires(df, aires, chunk=4096):
    """Associe chaque point (x, y, z) à l'aire NavMesh la plus proche, puis joint vers_A, vers_B, moitie_CT, orientation."""
    schema_aires = aires.select('area_id', 'vers_A', 'vers_B', 'moitie_CT')
    tA, tB = pl.col('vers_A'), pl.col('vers_B')
    orient = (
        pl.when(tA.is_not_null() & tB.is_not_null() & ((tA + tB) > 0))
        .then((tB - tA) / (tA + tB))
        .otherwise(0.0)
        .alias('orientation')
    )
    if df.height == 0:
        vide = df
        for col, dt in schema_aires.schema.items():
            if col not in vide.columns:
                vide = vide.with_columns(pl.lit(None, dtype=dt).alias(col))
        return vide.with_columns(pl.lit(None, dtype=pl.Float64).alias('orientation'))

    pts = np.column_stack([
        df['x'].fill_null(0.0).to_numpy().astype(np.float64),
        df['y'].fill_null(0.0).to_numpy().astype(np.float64),
        df['z'].fill_null(0.0).to_numpy().astype(np.float64),
    ])
    ax = aires['x'].to_numpy().astype(np.float64)[None, :]
    ay = aires['y'].to_numpy().astype(np.float64)[None, :]
    az = aires['z'].to_numpy().astype(np.float64)[None, :]
    area_ids = aires['area_id'].to_numpy()

    idx_min = np.empty(len(pts), dtype=np.int64)
    for start in range(0, len(pts), chunk):
        b = pts[start:start + chunk]
        d2 = (b[:, 0:1] - ax) ** 2 + (b[:, 1:2] - ay) ** 2 + (3.0 * (b[:, 2:3] - az)) ** 2
        idx_min[start:start + chunk] = np.argmin(d2, axis=1)

    return (
        df.with_columns(pl.Series('area_id', area_ids[idx_min], dtype=aires['area_id'].dtype))
        .join(schema_aires, on='area_id', how='left')
        .with_columns(orient)
    )


# ---------- Contexte connu avant le départ du round -------------------------------------------------------------------
def contexte_rounds(demo, r):
    """Variables connues dès seconde = 0 : économie fin de freeze time + historique des rounds précédents (`_prec`)."""
    e = economie(demo, r)
    e_wide = calculs.en_colonnes(
        e.select(
            'round', 'camp', 'type_achat',
            valeur_equip_debut='valeur_equip',
            argent_debut='argent',
        )
    )
    e_wide = e_wide.with_columns(
        ((pl.col('valeur_equip_debut_T') + 1000.0) / (pl.col('valeur_equip_debut_CT') + 1000.0))
        .log()
        .alias('log_ratio_equip')
    )

    # Historique des rounds précédents par équipe (shift(1) : le round en cours n'est jamais vu)
    base = pl.concat([
        r.select(
            'round', 'mi_temps',
            camp=pl.lit(c),
            equipe=pl.col(f'equipe_{c}'),
            un=pl.lit(1),
            gagne=(pl.col('vainqueur') == c).cast(pl.Int32),
            pose_A=((pl.col('site') == 1) & (c == 'T')).cast(pl.Int32),
            pose_B=((pl.col('site') == 2) & (c == 'T')).cast(pl.Int32),
        )
        for c in ('T', 'CT')
    ])

    k_adv = dans_round(demo.kills.filter(ADVERSE), r).with_columns(camp=camp('attacker_side'))
    entry = (
        k_adv.sort('tick').group_by('round').first()
        .select('round', 'camp', entry=pl.lit(1))
    )

    joueurs = rating(demo, r).join(base.select('round', 'camp', 'equipe'), on=['round', 'camp'])
    awper = (
        joueurs.group_by('equipe', 'name').agg(pl.col('awp').sum())
        .filter(pl.col('awp') > 0)
        .sort('awp', 'name', descending=True)
        .group_by('equipe', maintain_order=True).first()
        .select('equipe', awper='name')
    )
    note_awp = (
        joueurs.join(awper, left_on=['equipe', 'name'], right_on=['equipe', 'awper'])
        .select('round', 'camp', rating_awp='rating')
    )
    adr = joueurs.group_by('round', 'camp').agg(adr=pl.col('degats').sum() / 5.0)

    b = base.join(awper, on='equipe', how='left')
    for t in (entry, note_awp, adr):
        b = b.join(t, on=['round', 'camp'], how='left')
    b = b.with_columns(
        pl.col('entry', 'adr').fill_null(0.0),
    ).sort('round', 'camp', descending=[False, True])

    total = lambda x, cle: x.fill_null(0).cum_sum().shift(1).over(cle)
    taux = lambda num, den, cle: pl.when(total(den, cle) > 0).then(total(num, cle) / total(den, cle))
    c = pl.col

    hist = b.sort('round').select(
        'round', 'camp', 'awper',
        score=total(c('gagne'), 'equipe').fill_null(0),
        momentum=(2 * c('gagne') - 1).ewm_mean(alpha=0.3).shift(1).over('equipe'),
        preference_A=((total(c('pose_A'), 'equipe').fill_null(0) + 1.0)
                      / (total(c('pose_A') + c('pose_B'), 'equipe').fill_null(0) + 2.0)),
        entry=taux(c('entry'), c('un'), ['equipe', 'mi_temps']),
        adr=taux(c('adr'), c('adr').is_not_null().cast(pl.Int32), 'equipe'),
        rating_awp=taux(c('rating_awp'), c('rating_awp').is_not_null().cast(pl.Int32), 'equipe'),
    )

    ctx_eq = calculs.en_colonnes(hist.select('round', 'camp', 'awper', 'score', 'momentum', 'preference_A'))
    prec = calculs.en_colonnes(hist.select('round', 'camp', 'entry', 'adr', 'rating_awp'), '_prec').drop('entry_CT_prec')

    out = (
        r.select('round', 'equipe_T', 'equipe_CT', 'vainqueur', 'site')
        .join(ctx_eq.select('round', 'awper_T', 'awper_CT', 'momentum_T', 'preference_A_T',
                            ecart_score=pl.col('score_T') - pl.col('score_CT')), on='round')
        .join(e_wide, on='round')
        .join(prec, on='round')
    )
    return out


# ---------- Table temporelle : 1 ligne = 1 seconde --------------------------------------------------------------------
def _grille_secondes(r, pas):
    """Construit la grille (round, seconde, tick, pose) pour chaque seconde de chaque round."""
    lignes = []
    pas_ticks = int(round(pas * S))
    for row in r.select('round', 'gel', 'fin', 'pose').iter_rows(named=True):
        gel, fin, pose = int(row['gel']), int(row['fin']), row['pose']
        rn = int(row['round'])
        for k, tick in enumerate(range(gel, fin + 1, pas_ticks)):
            lignes.append((rn, k * pas, tick, pose))
    return pl.DataFrame(
        lignes,
        schema={'round': r['round'].dtype, 'seconde': pl.Int32, 'tick': pl.Int64, 'pose': r['pose'].dtype},
        orient='row',
    )


def table_secondes(demo, match, major, pas=1):
    """Une démo -> une table temporelle (1 ligne = 1 seconde de round, sans fuite d'information)."""
    r = lire_rounds(demo).filter(pl.col('fin') >= pl.col('gel'))
    aires, sol = lire_carte(demo, r)
    r = completer_sites(r, aires, sol)
    ctx = contexte_rounds(demo, r)

    grille = _grille_secondes(r, pas)
    pose_col = pl.col('pose')
    grille = grille.with_columns(
        bombe_posee=(pose_col.is_not_null() & (pl.col('tick') >= pose_col)).cast(pl.Int8),
        avant_pose=(pose_col.is_null() | (pl.col('tick') < pose_col)).cast(pl.Int8),
        temps_depuis_pose=pl.when(pose_col.is_not_null() & (pl.col('tick') >= pose_col))
        .then((pl.col('tick') - pose_col) / float(S))
        .otherwise(0.0),
    ).with_columns(
        temps_restant=pl.when(pl.col('bombe_posee') == 1)
        .then((40.0 - pl.col('temps_depuis_pose')).clip(0.0))
        .otherwise((115.0 - pl.col('seconde').cast(pl.Float64)).clip(0.0))
    ).drop('pose')

    # --- Snapshots aux ticks de la grille ---
    ticks_uniques = sorted(grille['tick'].unique().to_list())
    snaps = (
        demo.snapshots(ticks=ticks_uniques)
        .filter(pl.col('side').is_in(['terrorist', 'counter-terrorist']))
        .with_columns(tick=pl.col('tick').cast(pl.Int64), camp=camp('side'))
        .join(grille.select('round', 'seconde', 'tick'), on='tick', how='inner')
    )
    vivants = snaps.filter(pl.col('health') > 0)
    vivants = projeter_aires(vivants, aires)

    T = pl.col('camp') == 'T'
    CT = pl.col('camp') == 'CT'
    signe = pl.when(T).then(1.0).otherwise(-1.0)
    vie = pl.col('health').cast(pl.Float64) / 100.0
    pres = lambda col: (-0.5 * (pl.col(col).fill_null(999.0) / 3.0) ** 2).exp()
    util = (
        pl.col('flashbangs').fill_null(0)
        + pl.col('smoke_grenades').fill_null(0)
        + pl.col('he_grenades').fill_null(0)
        + pl.col('fire_grenades').fill_null(0)
    )
    disp = lambda mask: (
        ((pl.col('x') - pl.col('x').filter(mask).mean()) ** 2
         + (pl.col('y') - pl.col('y').filter(mask).mean()) ** 2).sqrt()
        .filter(mask).mean()
    )
    mat = lambda mask: (pl.col('equipment_value').cast(pl.Float64) * vie).filter(mask).sum() + 500.0

    etat_vivants = vivants.group_by('round', 'seconde', 'tick').agg(
        vivants_T=T.sum().cast(pl.Int32),
        vivants_CT=CT.sum().cast(pl.Int32),
        pv_T=pl.col('health').filter(T).sum().cast(pl.Int32),
        pv_CT=pl.col('health').filter(CT).sum().cast(pl.Int32),
        armure_vivants_T=pl.col('armor').filter(T).sum().cast(pl.Int32),
        armure_vivants_CT=pl.col('armor').filter(CT).sum().cast(pl.Int32),
        casques_vivants_T=pl.col('has_helmet').filter(T).sum().cast(pl.Int32),
        casques_vivants_CT=pl.col('has_helmet').filter(CT).sum().cast(pl.Int32),
        kits_vivants_CT=pl.col('has_defuser').filter(CT).sum().cast(pl.Int32),
        armes_principales_T=pl.col('primary_weapon').is_not_null().filter(T).sum().cast(pl.Int32),
        armes_principales_CT=pl.col('primary_weapon').is_not_null().filter(CT).sum().cast(pl.Int32),
        awp_vivants_T=(pl.col('primary_weapon') == 'awp').filter(T).sum().cast(pl.Int32),
        awp_vivants_CT=(pl.col('primary_weapon') == 'awp').filter(CT).sum().cast(pl.Int32),
        equip_vivants_T=pl.col('equipment_value').filter(T).sum().cast(pl.Int32),
        equip_vivants_CT=pl.col('equipment_value').filter(CT).sum().cast(pl.Int32),
        avantage_materiel=(mat(T) / mat(CT)).log(),
        util_restant_T=util.filter(T).sum().cast(pl.Int32),
        util_restant_CT=util.filter(CT).sum().cast(pl.Int32),
        en_desamorcage=pl.col('is_defusing').filter(CT).any().fill_null(False).cast(pl.Int8),
        aveugles_T=pl.col('is_blinded').filter(T).sum().cast(pl.Int32),
        aveugles_CT=pl.col('is_blinded').filter(CT).sum().cast(pl.Int32),
        T_en_moitie_CT=pl.col('moitie_CT').fill_null(False).filter(T).sum().cast(pl.Int32),
        orientation_T=pl.col('orientation').filter(T).mean(),
        orientation_CT=pl.col('orientation').filter(CT).mean(),
        presence_A=(signe * vie * pres('vers_A')).sum(),
        presence_B=(signe * vie * pres('vers_B')).sum(),
        dispersion_T=disp(T),
        dispersion_CT=disp(CT),
        vitesse_T=pl.col('velocity').filter(T).mean(),
        part_marche_T=pl.col('is_walking').cast(pl.Float64).filter(T).mean(),
    ).with_columns(
        avantage_numerique=(pl.col('vivants_T') - pl.col('vivants_CT')).cast(pl.Int32),
        dispersion_T=pl.col('dispersion_T').fill_null(0.0),
        dispersion_CT=pl.col('dispersion_CT').fill_null(0.0),
        vitesse_T=pl.col('vitesse_T').fill_null(0.0),
        part_marche_T=pl.col('part_marche_T').fill_null(0.0),
    )

    # --- Position causale de la bombe (posée / portée / tombée au sol <= tick) ---
    porteur = (
        vivants.filter(pl.col('has_bomb'))
        .group_by('round', 'seconde', 'tick')
        .agg(
            orient_porteur=pl.col('orientation').first(),
            dist_porteur=pl.min_horizontal('vers_A', 'vers_B').first(),
        )
    )

    pose_pos = r.filter(pl.col('pose').is_not_null()).select(
        'round',
        x=pl.col('lieu_pose').list.get(0),
        y=pl.col('lieu_pose').list.get(1),
        z=pl.col('lieu_pose').list.get(2),
    )
    pose_pos = projeter_aires(pose_pos, aires).select('round', orient_pose='orientation')

    drops = (
        dans_round(demo.bomb.filter(pl.col('event') == 'drop'), r)
        .select('round', tick=pl.col('tick').cast(pl.Int64), x='x', y='y', z='z')
    )
    drops = projeter_aires(drops, aires).select(
        'round', 'tick', orient_drop='orientation', dist_drop=pl.min_horizontal('vers_A', 'vers_B')
    ).sort('tick')

    # --- Événements causaux cumulés <= tick ---
    dg_raw = (
        dans_round(demo.damages.filter(ADVERSE), r)
        .with_columns(
            camp=camp('attacker_side'),
            tick=pl.col('tick').cast(pl.Int64),
            reel=pl.min_horizontal('dmg_health', pl.col('health_pre').fill_null(100)).cast(pl.Float64),
        )
        .sort('tick')
    )
    dg_cum_T = dg_raw.filter(T).with_columns(degats_cumules_T=pl.col('reel').cum_sum().over('round')).select('round', 'tick', 'degats_cumules_T')
    dg_cum_CT = dg_raw.filter(CT).with_columns(degats_cumules_CT=pl.col('reel').cum_sum().over('round')).select('round', 'tick', 'degats_cumules_CT')
    dg_dernier = dg_raw.select('round', 'tick', dernier_degat_tick=pl.col('tick'))

    k_raw = (
        dans_round(demo.kills.filter(ADVERSE), r)
        .with_columns(camp=camp('attacker_side'), tick=pl.col('tick').cast(pl.Int64))
        .sort('tick')
    )
    k_cum_T = k_raw.filter(T).with_columns(kills_cumules_T=pl.lit(1, dtype=pl.Int32).cum_sum().over('round')).select('round', 'tick', 'kills_cumules_T')
    k_cum_CT = k_raw.filter(CT).with_columns(kills_cumules_CT=pl.lit(1, dtype=pl.Int32).cum_sum().over('round')).select('round', 'tick', 'kills_cumules_CT')

    # Pression cumulée des grenades T déjà éclatées <= tick
    gren_raw = (
        demo.grenades.sort('tick')
        .group_by('entity_id', 'start_tick')
        .agg(
            camp=camp('thrower_side').first(),
            tick=pl.col('tick').last().cast(pl.Int64),
            x=pl.col('x').last(),
            y=pl.col('y').last(),
            z=pl.col('z').last(),
        )
    )
    gren_T = dans_round(gren_raw.filter(pl.col('camp') == 'T'), r)
    gren_T = projeter_aires(gren_T, aires).with_columns(
        delta_p=(pres('vers_A') - pres('vers_B'))
    ).sort('tick')
    gren_cum = gren_T.with_columns(
        pression_grenades_T=pl.col('delta_p').cum_sum().over('round')
    ).select('round', 'tick', 'pression_grenades_T')

    # Fumées T et feux actifs à chaque seconde (start_tick <= tick < end_tick)
    smokes_T = dans_round(
        demo.smokes.filter(pl.col('thrower_side') == 'terrorist').with_columns(tick=pl.col('start_tick').cast(pl.Int64)),
        r,
    )
    smokes_T = projeter_aires(smokes_T, aires).select(
        'round', start_tick=pl.col('start_tick').cast(pl.Int64), end_tick=pl.col('end_tick').cast(pl.Int64),
        pA=pres('vers_A'), pB=pres('vers_B'),
    )
    smokes_act = (
        grille.select('round', 'seconde', 'tick')
        .join(smokes_T, on='round', how='inner')
        .filter((pl.col('start_tick') <= pl.col('tick')) & (pl.col('tick') < pl.col('end_tick')))
        .group_by('round', 'seconde', 'tick')
        .agg(fumees_actives_A=pl.col('pA').sum(), fumees_actives_B=pl.col('pB').sum())
    )

    fires_all = dans_round(demo.fires.with_columns(tick=pl.col('start_tick').cast(pl.Int64)), r)
    fires_all = projeter_aires(fires_all, aires).select(
        'round', start_tick=pl.col('start_tick').cast(pl.Int64), end_tick=pl.col('end_tick').cast(pl.Int64),
        pA=pres('vers_A'), pB=pres('vers_B'),
    )
    fires_act = (
        grille.select('round', 'seconde', 'tick')
        .join(fires_all, on='round', how='inner')
        .filter((pl.col('start_tick') <= pl.col('tick')) & (pl.col('tick') < pl.col('end_tick')))
        .group_by('round', 'seconde', 'tick')
        .agg(feux_actifs_A=pl.col('pA').sum(), feux_actifs_B=pl.col('pB').sum())
    )

    # --- Assemblage sur la grille triée par tick ---
    d = grille.sort('round', 'tick')
    for part in (etat_vivants, porteur, smokes_act, fires_act):
        d = d.join(part, on=['round', 'seconde', 'tick'], how='left')
    d = d.join(pose_pos, on='round', how='left').sort('round', 'tick')

    for asof_df in (drops, dg_cum_T, dg_cum_CT, dg_dernier, k_cum_T, k_cum_CT, gren_cum):
        d = d.join_asof(asof_df.sort('round', 'tick'), on='tick', by='round', strategy='backward', check_sortedness=False)

    # Remplissage des valeurs par défaut & orientation_T forward-fill si tous les T sont morts
    zero_int = [
        'vivants_T', 'vivants_CT', 'avantage_numerique', 'pv_T', 'pv_CT',
        'armure_vivants_T', 'armure_vivants_CT', 'casques_vivants_T', 'casques_vivants_CT', 'kits_vivants_CT',
        'armes_principales_T', 'armes_principales_CT', 'awp_vivants_T', 'awp_vivants_CT',
        'equip_vivants_T', 'equip_vivants_CT', 'util_restant_T', 'util_restant_CT',
        'en_desamorcage', 'aveugles_T', 'aveugles_CT', 'T_en_moitie_CT',
        'kills_cumules_T', 'kills_cumules_CT',
    ]
    zero_flt = [
        'avantage_materiel', 'presence_A', 'presence_B', 'dispersion_T', 'dispersion_CT',
        'vitesse_T', 'part_marche_T', 'degats_cumules_T', 'degats_cumules_CT',
        'pression_grenades_T', 'fumees_actives_A', 'fumees_actives_B', 'feux_actifs_A', 'feux_actifs_B',
    ]
    d = d.with_columns(
        *[pl.col(c).fill_null(0) for c in zero_int],
        *[pl.col(c).fill_null(0.0) for c in zero_flt],
        orientation_T=pl.col('orientation_T').forward_fill().over('round').fill_null(0.0),
        orientation_CT=pl.col('orientation_CT').forward_fill().over('round').fill_null(0.0),
        calme_depuis=pl.when(pl.col('dernier_degat_tick').is_not_null())
        .then((pl.col('tick') - pl.col('dernier_degat_tick')) / float(S))
        .otherwise(pl.col('seconde').cast(pl.Float64)),
        orientation_bombe=pl.when(pl.col('bombe_posee') == 1)
        .then(pl.col('orient_pose'))
        .otherwise(pl.coalesce('orient_porteur', 'orient_drop', pl.col('orientation_T').forward_fill().over('round'), pl.lit(0.0)))
        .fill_null(0.0),
        dist_bombe_site=pl.when(pl.col('bombe_posee') == 1)
        .then(0.0)
        .otherwise(pl.coalesce('dist_porteur', 'dist_drop'))
        .fill_null(0.0),
    ).drop('tick', 'orient_pose', 'orient_porteur', 'orient_drop', 'dist_porteur', 'dist_drop', 'dernier_degat_tick')

    d = d.with_columns(
        indice_attaque_A=pl.mean_horizontal(
            'orientation_T',
            'orientation_bombe',
            (pl.col('presence_A') - pl.col('presence_B')).tanh(),
            pl.col('pression_grenades_T').tanh(),
        )
    )

    # Jointure contexte du round + métadonnées
    d = d.join(ctx, on='round', how='left')
    d = d.with_columns(
        pl.lit(match).alias('match'),
        pl.lit(major).alias('major'),
        pl.lit(demo.header['map_name']).alias('carte'),
        T_gagne=(pl.col('vainqueur') == 'T').cast(pl.Int8),
    )

    ordre = [
        'match', 'major', 'carte', 'round', 'seconde', 'equipe_T', 'equipe_CT', 'awper_T', 'awper_CT',
        'vainqueur', 'T_gagne', 'site', 'avant_pose',
    ]
    reste = [c for c in d.columns if c not in ordre]
    d = d.select(*ordre, *reste).sort('round', 'seconde')
    return d.with_columns(pl.col(pl.Float32, pl.Float64).round(4))


# ---------- Tous les matchs ensemble ----------------------------------------------------------------------------------
def assembler_temporel(fichiers, test=()):
    """Réunit les tables par match et ajoute `jeu`, `defaite_vs_eco_*` et `awper_comp_*` (calculés à l'échelle du round)."""
    tables = [
        pl.read_parquet(f) if Path(f).suffix == '.parquet' else pl.read_csv(f, infer_schema_length=None)
        for f in fichiers
    ]
    d = pl.concat(tables, how='vertical_relaxed')
    cle_dup = ['carte', 'round', 'seconde', 'equipe_T', 'equipe_CT', 'vainqueur', 'site', 'pv_T', 'pv_CT']
    d = d.unique(cle_dup, maintain_order=True)

    simple = lambda nom: (
        pl.col(nom).str.to_lowercase().str.replace_all(r'\b(team|esports?|gaming|clan)\b', '').str.strip_chars()
    )
    nom = pl.col('major') + '/' + pl.col('match')
    en_test = pl.any_horizontal(pl.lit(False), *[nom.str.contains(x, literal=True) for x in test])
    d = d.with_columns(
        jeu=pl.when(en_test).then(pl.lit('test')).otherwise(pl.lit('train')),
        nom_T=simple('equipe_T'),
        nom_CT=simple('equipe_CT'),
    )

    # Agrégats inter-matchs calculés sur 1 ligne par round pour ne pas sur-pondérer les rounds longs
    rounds_uniq = d.sort('seconde').group_by('match', 'major', 'carte', 'round', maintain_order=True).first()
    train = (pl.col('jeu') == 'train').cast(pl.Int32)

    eco = pl.concat([
        rounds_uniq.select(
            'match',
            equipe=f'nom_{c}',
            perdu=pl.col('vainqueur') == a,
            den=pl.col(f'type_achat_{a}').is_in(['full_eco', 'eco']) * train,
        )
        for c, a in (('T', 'CT'), ('CT', 'T'))
    ])
    eco = calculs.autres_matchs(eco.with_columns(num=pl.col('den') * pl.col('perdu')), 'equipe')

    top = pl.read_csv(calculs.TOP10).select('major', simple('equipe').alias('adversaire'), top=pl.lit(1))
    fin = rounds_uniq.sort('round').group_by('match', 'carte').last()
    note = pl.concat([
        fin.select(
            'match', 'major',
            awper=f'awper_{c}',
            adversaire=f'nom_{a}',
            train=train,
            note=pl.col(f'rating_awp_{c}_prec').cast(pl.Float64),
        )
        for c, a in (('T', 'CT'), ('CT', 'T'))
    ]).drop_nulls('note').join(top, on=['major', 'adversaire'], how='left')
    note = note.with_columns(den=(pl.col('train') * pl.col('top')).fill_null(0))
    note = calculs.autres_matchs(note.with_columns(num=pl.col('den') * pl.col('note')), 'awper')

    for c in ('T', 'CT'):
        d = (
            d.join(eco.rename({'equipe': f'nom_{c}', 'valeur': f'defaite_vs_eco_{c}'}), on=['match', f'nom_{c}'], how='left')
            .join(note.rename({'awper': f'awper_{c}', 'valeur': 'ref'}), on=['match', f'awper_{c}'], how='left')
            .with_columns((100.0 * (pl.col(f'rating_awp_{c}_prec').cast(pl.Float64) / pl.col('ref') - 1.0)).alias(f'awper_comp_{c}'))
            .drop('ref', f'nom_{c}')
        )

    nouvelles = [f'{x}_{c}' for x in ('defaite_vs_eco', 'awper_comp') for c in ('T', 'CT')]
    premier = ['match', 'major', 'jeu', 'carte', 'round', 'seconde', 'equipe_T', 'equipe_CT', 'awper_T', 'awper_CT',
               'vainqueur', 'T_gagne', 'site', 'avant_pose']
    reste = [c for c in d.columns if c not in premier and c not in nouvelles]
    d = d.select(*premier, *reste, *nouvelles)
    return d.with_columns(pl.col(pl.Float64).round(4)).sort('match', 'carte', 'round', 'seconde')
