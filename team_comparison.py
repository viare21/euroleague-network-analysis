import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text

# ============================================================
# Assist network metrics for every team of one season (regular season only),
# to place the champion against the rest of the league.
# Same assist-to-basket linking rules as the single-team script.
# ============================================================

# %% Settings and data loading
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "..", "csv_euroleague")
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

SEASON = 'E2025'
PHASE = 'REGULAR SEASON'

MADE = {'2FGM': 2, '3FGM': 3, 'LAYUPMD': 2, 'DUNK': 2, 'FTM': 1}
TWO_PT = {'2FGM', 'LAYUPMD', 'DUNK'}
# Events that can sit between a basket and its assist without breaking the link
NEUTRAL = {'IN', 'OUT', 'RV', 'CM', 'TOUT', 'TOUT_TV', 'CCH', 'FV', 'AG'}
MAX_STEPS = 6

BG, NAVY = '#FBFCEE', '#16233F'
GREEN, GREY = '#2A9D6F', '#C9CCC0'   # swap with the project accent hex codes

pbp = pd.read_csv(os.path.join(DATA_DIR, "euroleague_play_by_play.csv"), low_memory=False)
header = pd.read_csv(os.path.join(DATA_DIR, "euroleague_header.csv"))
box = pd.read_csv(os.path.join(DATA_DIR, "euroleague_box_score.csv"), low_memory=False)

header = header[header['season_code'] == SEASON].copy()
for c in ['team_id_a', 'team_id_b']:
    header[c] = header[c].astype(str).str.strip()

# Champion of the season: the final is the only Final Four game between two semifinal winners
ff = header[header['phase'] == 'FINAL FOUR'].copy()
ff['winner_id'] = np.where(ff['score_a'] > ff['score_b'], ff['team_id_a'], ff['team_id_b'])
ff['winner'] = np.where(ff['score_a'] > ff['score_b'], ff['team_a'], ff['team_b'])
champion_id, champion_name = None, None
for idx, game in ff.iterrows():
    if {game['team_id_a'], game['team_id_b']} <= set(ff.drop(idx)['winner_id']):
        champion_id, champion_name = game['winner_id'], game['winner']
print(f"Champion {SEASON}: {champion_name} ({champion_id})")

# Regular season games only, so every team has the same schedule
rs_games = set(header.loc[header['phase'] == PHASE, 'game_id'])
team_names = pd.concat([
    header[['team_id_a', 'team_a']].set_axis(['team_id', 'team'], axis=1),
    header[['team_id_b', 'team_b']].set_axis(['team_id', 'team'], axis=1),
]).drop_duplicates('team_id').set_index('team_id')['team']

# Three-letter codes and short club names without sponsors, used in the figures
# (fall back to the play-by-play code and the official name for teams not in the file)
labels_path = os.path.join(BASE_DIR, "team_labels.csv")
team_labels = (pd.read_csv(labels_path).set_index('team_id') if os.path.exists(labels_path)
               else pd.DataFrame(columns=['code', 'name']))

pbp = pbp[pbp['game_id'].isin(rs_games)].copy()
box = box[box['game_id'].isin(rs_games)].copy()
for df, cols in [(pbp, ['team_id', 'player_id', 'play_type']), (box, ['team_id', 'player_id'])]:
    for c in cols:
        df[c] = df[c].astype(str).str.strip()
box = box[box['player_id'] != box['team_id']].copy()   # drop the team totals rows

pbp = pbp.sort_values(['game_id', 'number_of_play']).reset_index(drop=True)
print(f"Regular season games: {len(rs_games)}, in play by play: {pbp['game_id'].nunique()}, "
      f"in box score: {box['game_id'].nunique()}")

def nice_team(name):
    """Title case, but keep acronyms as they are: two letters (FC, AS), digits (EA7) or no vowels (LDLC)."""
    def keep(w):
        return len(w) <= 2 or any(ch.isdigit() for ch in w) or not any(ch in 'AEIOU' for ch in w)
    return ' '.join(w if keep(w) else w.title() for w in name.split())


# %% 1. Link every assist to its basket (all teams)
games = pbp['game_id'].values
teams = pbp['team_id'].values
plays = pbp['play_type'].values
players = pbp['player_id'].values
n = len(pbp)


def find_basket(i, step):
    """Walk from assist i in direction step, skipping neutral events. Return the basket index or None."""
    j = i + step
    for _ in range(MAX_STEPS):
        if j < 0 or j >= n or games[j] != games[i]:
            return None
        if plays[j] in NEUTRAL or plays[j] == 'AS':
            j += step
            continue
        if teams[j] == teams[i] and plays[j] in MADE:
            return j
        return None
    return None


edge_rows = []
n_unmatched, n_self = 0, 0
for i in np.where(plays == 'AS')[0]:
    j = find_basket(i, -1)
    if j is None:
        j = find_basket(i, +1)
    if j is None:
        n_unmatched += 1
        continue
    if players[i] == players[j]:
        n_self += 1
        continue
    edge_rows.append((teams[i], players[i], players[j], plays[j]))

assists = pd.DataFrame(edge_rows, columns=['team_id', 'assister_id', 'scorer_id', 'shot_type'])
print(f"Assists linked: {len(assists)}, unmatched: {n_unmatched}, self-assists dropped: {n_self}")

# %% 2. Team-level metrics


def minutes_to_float(m):
    """'MM:SS' to minutes. DNP or missing values become 0."""
    try:
        mm, ss = str(m).split(':')
        return int(mm) + int(ss) / 60
    except ValueError:
        return 0.0


def effective_number(counts):
    """1 / sum of squared shares: how many equal contributors would give the same concentration."""
    counts = counts[counts > 0]
    shares = counts / counts.sum()
    return 1 / (shares ** 2).sum()


box['min_float'] = box['minutes'].apply(minutes_to_float)

rows = []
for team_id, tb in box.groupby('team_id'):
    ta = assists[assists['team_id'] == team_id]
    given = ta['assister_id'].value_counts()
    received = ta['scorer_id'].value_counts()
    minutes = tb.groupby('player_id')['min_float'].sum()
    pairs = ta.groupby(['assister_id', 'scorer_id']).size()
    names = tb.groupby('player_id')['player'].first().str.split(',').str[0].str.title()
    top_assister, top_scorer = pairs.idxmax()

    fgm2, fgm3 = tb['two_points_made'].sum(), tb['three_points_made'].sum()
    ast2 = ta['shot_type'].isin(TWO_PT).sum()
    ast3 = (ta['shot_type'] == '3FGM').sum()

    rows.append({
        'team_id': team_id,
        'team': team_names.get(team_id, team_id),
        'games': tb['game_id'].nunique(),
        'ast_box': tb['assists'].sum(),
        'ast_linked': len(ta),
        'eff_creators': effective_number(given),
        'eff_finishers': effective_number(received),
        'eff_minutes': effective_number(minutes),
        'top_creator_share': given.max() / given.sum(),
        'top_pair_share': pairs.max() / pairs.sum(),
        'top_pair': f"{names.get(top_assister, top_assister)} -> {names.get(top_scorer, top_scorer)}",
        'top_pair_n': pairs.max(),
        'ast_share': (ast2 + ast3) / (fgm2 + fgm3),
        'ast_share_2': ast2 / fgm2,
        'ast_share_3': ast3 / fgm3,
        'fgm2': fgm2, 'fgm3': fgm3, 'ast2': ast2, 'ast3': ast3,
    })

tab = pd.DataFrame(rows).set_index('team_id')
tab['code'] = [team_labels['code'].get(t, t) for t in tab.index]
tab['label'] = [team_labels['name'].get(t, nice_team(name)) for t, name in zip(tab.index, tab['team'])]
tab['linked_vs_box'] = tab['ast_linked'] / tab['ast_box']
# Above 1: assists are spread over more players than minutes are; below 1: more concentrated
tab['creators_vs_minutes'] = tab['eff_creators'] / tab['eff_minutes']
tab['finishers_vs_minutes'] = tab['eff_finishers'] / tab['eff_minutes']

show = ['team', 'games', 'linked_vs_box', 'eff_minutes', 'eff_creators', 'creators_vs_minutes',
        'eff_finishers', 'finishers_vs_minutes', 'top_creator_share', 'top_pair_share',
        'ast_share', 'ast_share_2', 'ast_share_3']
print("\n" + tab.sort_values('creators_vs_minutes')[show].round(3).to_string())

# Most frequent passer-scorer pair of every team
print("\n" + tab.sort_values('top_pair_share', ascending=False)[
    ['code', 'top_pair', 'top_pair_n', 'top_pair_share']].round(3).to_string())

# League reference values: pooled sums, never averages of team percentages
league_ast_share = (tab['ast2'].sum() + tab['ast3'].sum()) / (tab['fgm2'].sum() + tab['fgm3'].sum())
print(f"\nLeague: {league_ast_share:.1%} of made field goals assisted "
      f"(2PT {tab['ast2'].sum() / tab['fgm2'].sum():.1%}, 3PT {tab['ast3'].sum() / tab['fgm3'].sum():.1%})")
print(f"Champion rank (1 = most distributed): creators/minutes "
      f"{int(tab['creators_vs_minutes'].rank(ascending=False)[champion_id])} of {len(tab)}, "
      f"assisted share {int(tab['ast_share'].rank(ascending=False)[champion_id])} of {len(tab)}")

season_label = f"{SEASON[1:]}-{int(SEASON[1:]) + 1}"


def style_axes(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=NAVY)


# %% 3. Figure 1: creators and finishers relative to the rotation
# Ratio = effective number of creators (or finishers) / effective number of players by minutes.
# 1 means assists are spread exactly as minutes are; lower values mean more concentrated.
is_champ = tab.index == champion_id
x_avg = tab['creators_vs_minutes'].mean()
y_avg = tab['finishers_vs_minutes'].mean()

fig, ax = plt.subplots(figsize=(10, 8.5), facecolor=BG)
ax.set_facecolor(BG)
ax.axvline(x_avg, ls='--', lw=1, color=GREY, zorder=1)
ax.axhline(y_avg, ls='--', lw=1, color=GREY, zorder=1)
ax.scatter(tab.loc[~is_champ, 'creators_vs_minutes'], tab.loc[~is_champ, 'finishers_vs_minutes'],
           s=110, color=GREY, edgecolors=BG, linewidths=2, zorder=2)
ax.scatter(tab.loc[is_champ, 'creators_vs_minutes'], tab.loc[is_champ, 'finishers_vs_minutes'],
           s=220, color=GREEN, edgecolors=BG, linewidths=2, zorder=3)

# Leave an empty band above and below the points for the quadrant titles
x_min, x_max = tab['creators_vs_minutes'].min(), tab['creators_vs_minutes'].max()
y_min, y_max = tab['finishers_vs_minutes'].min(), tab['finishers_vs_minutes'].max()
x_pad, y_pad = (x_max - x_min) * 0.06, (y_max - y_min) * 0.16
ax.set_xlim(x_min - x_pad, x_max + x_pad)
ax.set_ylim(y_min - y_pad, y_max + y_pad)

texts = [ax.text(r.creators_vs_minutes, r.finishers_vs_minutes, r.code, fontsize=10, color=NAVY,
                 fontweight='bold' if idx == champion_id else 'normal')
         for idx, r in tab.iterrows()]
adjust_text(texts, ax=ax, expand=(1.3, 1.6), arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8))

# Quadrant titles, relative to the league averages (dashed lines)
quad = dict(fontsize=10, color=NAVY, alpha=0.75, fontweight='bold')
ax.text(0.01, 0.99, 'Passing concentrated,\nfinishing spread out', transform=ax.transAxes,
        ha='left', va='top', **quad)
ax.text(0.99, 0.99, 'Passing spread out,\nfinishing spread out', transform=ax.transAxes,
        ha='right', va='top', **quad)
ax.text(0.01, 0.01, 'Passing concentrated,\nfinishing concentrated', transform=ax.transAxes,
        ha='left', va='bottom', **quad)
ax.text(0.99, 0.01, 'Passing spread out,\nfinishing concentrated', transform=ax.transAxes,
        ha='right', va='bottom', **quad)

ax.set_xlabel('Passers relative to rotation (higher = assists spread over more passers)', color=NAVY)
ax.set_ylabel('Finishers relative to rotation (higher = assisted baskets spread over more scorers)', color=NAVY)
fig.suptitle(f"EuroLeague {season_label} regular season: how spread out is each team's passing?",
             color=NAVY, fontsize=14, x=0.02, ha='left')
fig.text(0.02, 0.925, 'Both axes: effective number of passers (or finishers) divided by effective number of players '
         'by minutes.\n1 = assists spread exactly as playing time; below 1 = more concentrated, above 1 = more spread out.'
         '\nDashed lines: league average. Quadrant titles are relative to the league average.',
         ha='left', va='top', fontsize=9, color=NAVY, alpha=0.8)
style_axes(ax)
plt.tight_layout(rect=(0, 0, 1, 0.88))
plt.savefig(os.path.join(IMG_DIR, "teams_creators_vs_finishers.png"), dpi=200,
            facecolor=fig.get_facecolor(), pad_inches=0.3)
plt.show()

# %% 4. Figure 2: share of made field goals that were assisted, by team
order = tab.sort_values('ast_share')
fig, ax = plt.subplots(figsize=(9, 9), facecolor=BG)
ax.set_facecolor(BG)
y = np.arange(len(order))
colors = [GREEN if idx == champion_id else GREY for idx in order.index]
ax.hlines(y, 0, order['ast_share'] * 100, color=GREY, lw=1, zorder=1)
ax.scatter(order['ast_share'] * 100, y, s=[160 if idx == champion_id else 90 for idx in order.index],
           color=colors, edgecolors=BG, linewidths=2, zorder=2)
ax.axvline(league_ast_share * 100, ls='--', lw=1, color=NAVY, alpha=0.5, zorder=1)
ax.text(league_ast_share * 100, len(order) - 0.3, f' League {league_ast_share:.1%}',
        fontsize=9, color=NAVY, alpha=0.8, va='bottom')
for yi, (idx, r) in zip(y, order.iterrows()):
    ax.text(r['ast_share'] * 100 + 0.4, yi, f"{r['ast_share']:.1%}", va='center', fontsize=9, color=NAVY)

ax.set_yticks(y)
ax.set_yticklabels(order['label'], color=NAVY)
for lbl, idx in zip(ax.get_yticklabels(), order.index):
    if idx == champion_id:
        lbl.set_fontweight('bold')
x_min = np.floor(order['ast_share'].min() * 100 / 5) * 5 - 5
ax.set_xlim(x_min, order['ast_share'].max() * 100 + 5)
ax.set_xlabel('Made field goals that were assisted (%)', color=NAVY)
fig.suptitle(f"EuroLeague {season_label} regular season: assisted field goals by team",
             color=NAVY, fontsize=14, x=0.02, ha='left')
style_axes(ax)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "teams_assisted_share.png"), dpi=200,
            facecolor=fig.get_facecolor(), pad_inches=0.3)
plt.show()
