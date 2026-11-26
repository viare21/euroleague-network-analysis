import os
import re
import math
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from adjustText import adjust_text

# ============================================================
# Assist network of the EuroLeague champion of one season.
# Every assist in the play-by-play is linked to the basket it created,
# giving a directed, weighted network: passer -> scorer.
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
PER_MINUTES = 30      # rates per 30 minutes
MIN_SHARE = 0.10      # rotation: at least 10% of the team's game minutes
EDGE_SHARE = 0.01     # graph: only pairs with at least 1% of the team's linked assists

MADE = {'2FGM': 2, '3FGM': 3, 'LAYUPMD': 2, 'DUNK': 2, 'FTM': 1}
# Events that can sit between a basket and its assist without breaking the link
NEUTRAL = {'IN', 'OUT', 'RV', 'CM', 'TOUT', 'TOUT_TV', 'CCH', 'FV', 'AG'}
MAX_STEPS = 6

BG, NAVY = '#FBFCEE', '#16233F'
GREEN, CORAL, GREY = '#2A9D6F', '#E76F51', '#C9CCC0'   # swap with the project accent hex codes
ROLE_CMAP = LinearSegmentedColormap.from_list('role', [CORAL, GREY, GREEN])

pbp = pd.read_csv(os.path.join(DATA_DIR, "euroleague_play_by_play.csv"), low_memory=False)
header = pd.read_csv(os.path.join(DATA_DIR, "euroleague_header.csv"))
box = pd.read_csv(os.path.join(DATA_DIR, "euroleague_box_score.csv"), low_memory=False)

pbp = pbp[pbp['season_code'] == SEASON].copy()
box = box[box['season_code'] == SEASON].copy()
header = header[header['season_code'] == SEASON].copy()

for df, cols in [(pbp, ['team_id', 'player_id', 'play_type']), (box, ['team_id', 'player_id'])]:
    for c in cols:
        df[c] = df[c].astype(str).str.strip()

pbp = pbp.sort_values(['game_id', 'number_of_play']).reset_index(drop=True)

# %% 1. Champion of the season
# The final is the only Final Four game played between two semifinal winners
ff = header[header['phase'] == 'FINAL FOUR'].copy()
ff['winner_id'] = np.where(ff['score_a'] > ff['score_b'], ff['team_id_a'], ff['team_id_b'])
ff['winner'] = np.where(ff['score_a'] > ff['score_b'], ff['team_a'], ff['team_b'])

champion_id, champion_name = None, None
for idx, game in ff.iterrows():
    if {game['team_id_a'], game['team_id_b']} <= set(ff.drop(idx)['winner_id']):
        champion_id, champion_name = str(game['winner_id']).strip(), game['winner']
print(f"Champion {SEASON}: {champion_name} ({champion_id})")

# %% 2. Link every assist to its basket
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
for i in np.where((plays == 'AS') & (teams == champion_id))[0]:
    j = find_basket(i, -1)          # main convention: assist logged right after the basket
    if j is None:
        j = find_basket(i, +1)
    if j is None:
        n_unmatched += 1
        continue
    if players[i] == players[j]:    # recording errors
        n_self += 1
        continue
    edge_rows.append((games[i], players[i], players[j], plays[j], MADE[plays[j]], j))

assists = pd.DataFrame(edge_rows, columns=['game_id', 'assister_id', 'scorer_id', 'shot_type', 'shot_points',
                                           'shot_idx'])
print(f"Assists linked: {len(assists)}, unmatched: {n_unmatched}, self-assists dropped: {n_self}")
print(assists['shot_type'].value_counts())

# %% 3. Check against the official box score
team_box = box[box['team_id'] == champion_id].copy()
team_box = team_box[team_box['player_id'] != champion_id]   # drop the team totals row


def minutes_to_float(m):
    """'MM:SS' to minutes. DNP or missing values become 0."""
    try:
        mm, ss = str(m).split(':')
        return int(mm) + int(ss) / 60
    except ValueError:
        return 0.0


team_box['min_float'] = team_box['minutes'].apply(minutes_to_float)

players_tab = team_box.groupby('player_id').agg(
    player=('player', 'first'),
    games=('min_float', lambda s: (s > 0).sum()),
    minutes=('min_float', 'sum'),
    ast_box=('assists', 'sum'),
)

players_tab['ast_given'] = assists['assister_id'].value_counts()
players_tab['ast_received'] = assists['scorer_id'].value_counts()
players_tab[['ast_given', 'ast_received']] = players_tab[['ast_given', 'ast_received']].fillna(0).astype(int)
players_tab['diff_vs_box'] = players_tab['ast_given'] - players_tab['ast_box']

print(f"\nGames in box score: {team_box['game_id'].nunique()}, "
      f"in play by play: {pbp.loc[pbp['team_id'] == champion_id, 'game_id'].nunique()}")
print(f"Total assists, box score: {players_tab['ast_box'].sum()}, linked: {players_tab['ast_given'].sum()}")

missing_ids = (set(assists['assister_id']) | set(assists['scorer_id'])) - set(players_tab.index)
print("Player ids in play by play but not in box score:", missing_ids)

# %% 4. Node table, rates per PER_MINUTES minutes
players_tab['given_rate'] = players_tab['ast_given'] / players_tab['minutes'] * PER_MINUTES
players_tab['received_rate'] = players_tab['ast_received'] / players_tab['minutes'] * PER_MINUTES

print("\n" + players_tab.sort_values('minutes', ascending=False).round(2).to_string())

# Who assists whom
pairs = assists.groupby(['assister_id', 'scorer_id']).size().rename('n').reset_index()
names = players_tab['player']
pairs['assister'] = pairs['assister_id'].map(names)
pairs['scorer'] = pairs['scorer_id'].map(names)
print("\n" + pairs.sort_values('n', ascending=False).head(15)[['assister', 'scorer', 'n']].to_string(index=False))

# %% 5. Player-level network metrics
G = nx.DiGraph()
for r in pairs.itertuples(index=False):
    G.add_edge(r.assister_id, r.scorer_id, weight=r.n)

hubs, authorities = nx.hits(G, max_iter=1000)
pagerank = nx.pagerank(G, weight='weight')

tot = players_tab['ast_given'] + players_tab['ast_received']
# Role index: -1 pure finisher, +1 pure creator
players_tab['role_index'] = (players_tab['ast_given'] - players_tab['ast_received']) / tot.replace(0, np.nan)
players_tab['hub'] = pd.Series(hubs)
players_tab['authority'] = pd.Series(authorities)
players_tab['pagerank'] = pd.Series(pagerank)
def nice_surname(full_name):
    """'MCKISSIC, SHAQUIELLE' -> 'McKissic'."""
    surname = full_name.split(',')[0].title()
    return re.sub(r"\bMc(\w)", lambda m: "Mc" + m.group(1).upper(), surname)


players_tab['surname'] = players_tab['player'].apply(nice_surname)

game_minutes = team_box['min_float'].sum() / 5
rotation = players_tab[players_tab['minutes'] >= MIN_SHARE * game_minutes].copy()
print(f"\nRotation threshold: {MIN_SHARE * game_minutes:.0f} minutes, players kept: {len(rotation)}")
print(rotation.sort_values('role_index', ascending=False)[
    ['player', 'minutes', 'given_rate', 'received_rate', 'role_index', 'hub', 'authority', 'pagerank']
].round(3).to_string())

# %% 6. Team-level metrics


def effective_number(counts):
    """1 / sum of squared shares: how many equal contributors would give the same concentration."""
    shares = counts / counts.sum()
    return 1 / (shares ** 2).sum()


print(f"\nEffective number of creators:   {effective_number(players_tab['ast_given']):.2f}")
print(f"Effective number of finishers:  {effective_number(players_tab['ast_received']):.2f}")
print(f"Top creator share of assists:   {players_tab['ast_given'].max() / players_tab['ast_given'].sum():.1%}")
print(f"Top pair share of assists:      {pairs['n'].max() / pairs['n'].sum():.1%}")

# %% 7. Figure 1: assist network (circle ordered from creators to finishers)
order = rotation.sort_values('role_index', ascending=False).index.tolist()
H = G.subgraph(order).copy()
min_edge = math.ceil(EDGE_SHARE * pairs['n'].sum())
edges = [(u, v) for u, v, w in H.edges(data='weight') if w >= min_edge]
widths = [H[u][v]['weight'] for u, v in edges]
max_w = max(widths)

# Creators at the top, finishers at the bottom, alternating left and right on a circle
y_vals = np.linspace(0.95, -0.95, len(order))
pos = {}
for k, (node, y) in enumerate(zip(order, y_vals)):
    side = -1 if k % 2 == 0 else 1
    pos[node] = np.array([side * np.sqrt(1 - y ** 2), y])
sizes = (rotation.loc[order, 'minutes'] / rotation['minutes'].max() * 2200).tolist()

fig, ax = plt.subplots(figsize=(11, 11), facecolor=BG)
ax.set_facecolor(BG)
nx.draw_networkx_edges(H, pos, edgelist=edges, nodelist=order, node_size=sizes,
                       width=[0.8 + 7 * w / max_w for w in widths], edge_color=NAVY, alpha=0.35,
                       arrows=True, arrowstyle='-|>', arrowsize=14, connectionstyle='arc3,rad=0.12', ax=ax)
nx.draw_networkx_nodes(H, pos, nodelist=order, node_size=sizes,
                       node_color=rotation.loc[order, 'role_index'], cmap=ROLE_CMAP, vmin=-1, vmax=1,
                       edgecolors=BG, linewidths=2.5, ax=ax)
for node in order:
    x, y = pos[node]
    ax.text(x * 1.17, y * 1.17, rotation.loc[node, 'surname'], ha='center', va='center',
            fontsize=12, color=NAVY)

cbar = fig.colorbar(ScalarMappable(norm=plt.Normalize(-1, 1), cmap=ROLE_CMAP), ax=ax,
                    orientation='horizontal', fraction=0.035, pad=0.02)
cbar.set_ticks([-1, 0, 1])
cbar.set_ticklabels(['Finisher (-1)', 'Balanced (0)', 'Creator (+1)'])
cbar.set_label('Role index', color=NAVY)
cbar.outline.set_visible(False)
cbar.ax.tick_params(colors=NAVY)

season_label = f"{SEASON[1:]}-{int(SEASON[1:]) + 1}"
ax.set_title(f"{champion_name.title()} {season_label}: assist network", color=NAVY, fontsize=16, loc='left')
ax.text(0, -1.32, f"Arrow from passer to scorer, width = number of assists (pairs with {min_edge}+ assists). "
        f"Node size = minutes played.", ha='center', fontsize=10, color=NAVY)
ax.set_xlim(-1.35, 1.35)
ax.set_ylim(-1.4, 1.3)
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "assist_network.png"), dpi=200,
            facecolor=fig.get_facecolor(), pad_inches=0.3)
plt.show()

# %% 8. Figure 2: assists given vs received per PER_MINUTES minutes
fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
ax.set_facecolor(BG)
lim = max(rotation['given_rate'].max(), rotation['received_rate'].max()) * 1.12
ax.plot([0, lim], [0, lim], ls='--', lw=1, color=GREY, zorder=1)
plot_df = rotation.sort_values('minutes', ascending=False)   # small circles drawn last, on top
ax.scatter(plot_df['given_rate'], plot_df['received_rate'],
           s=plot_df['minutes'] / plot_df['minutes'].max() * 900,
           c=plot_df['role_index'], cmap=ROLE_CMAP, vmin=-1, vmax=1,
           edgecolors=BG, linewidths=2, zorder=2)
texts = [ax.text(r.given_rate, r.received_rate, r.surname, fontsize=10, color=NAVY)
         for r in rotation.itertuples()]
adjust_text(texts, ax=ax, expand=(1.3, 1.6), arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8))

ax.text(lim * 0.97, lim * 0.05, 'Creators', ha='right', color=NAVY, fontsize=11, alpha=0.7)
ax.text(lim * 0.03, lim * 0.95, 'Finishers', ha='left', color=NAVY, fontsize=11, alpha=0.7)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel(f'Assists given per {PER_MINUTES} minutes', color=NAVY)
ax.set_ylabel(f'Assisted baskets received per {PER_MINUTES} minutes', color=NAVY)
ax.set_title(f"{champion_name.title()} {season_label}: who creates and who finishes",
             color=NAVY, fontsize=15, loc='left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
for s in ['left', 'bottom']:
    ax.spines[s].set_color(GREY)
ax.tick_params(colors=NAVY)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "given_vs_received.png"), dpi=200,
            facecolor=fig.get_facecolor(), pad_inches=0.3)
plt.show()

# %% 9. Share of each player's made field goals that were assisted
TWO_PT = {'2FGM', 'LAYUPMD', 'DUNK'}

fg_box = team_box.groupby('player_id')[['two_points_made', 'three_points_made']].sum()
players_tab['fgm2'] = fg_box['two_points_made']
players_tab['fgm3'] = fg_box['three_points_made']

ast2 = assists[assists['shot_type'].isin(TWO_PT)]['scorer_id'].value_counts()
ast3 = assists[assists['shot_type'] == '3FGM']['scorer_id'].value_counts()
players_tab['fgm2_ast'] = ast2.reindex(players_tab.index, fill_value=0)
players_tab['fgm3_ast'] = ast3.reindex(players_tab.index, fill_value=0)

fgm = players_tab['fgm2'] + players_tab['fgm3']
fgm_ast = players_tab['fgm2_ast'] + players_tab['fgm3_ast']
players_tab['ast_share'] = fgm_ast / fgm.replace(0, np.nan)
players_tab['ast_share_2'] = players_tab['fgm2_ast'] / players_tab['fgm2'].replace(0, np.nan)
players_tab['ast_share_3'] = players_tab['fgm3_ast'] / players_tab['fgm3'].replace(0, np.nan)
# Baskets the player scored without an assist
players_tab['unassisted_rate'] = (fgm - fgm_ast) / players_tab['minutes'] * PER_MINUTES

# Sanity check: assisted baskets can never exceed made baskets
print("Players with more assisted than made baskets:",
      players_tab.index[fgm_ast > fgm].tolist())

cols = ['fgm2', 'fgm2_ast', 'ast_share_2', 'fgm3', 'fgm3_ast', 'ast_share_3', 'ast_share', 'unassisted_rate']
rotation = rotation.drop(columns=[c for c in cols if c in rotation.columns]).join(players_tab[cols])
print(rotation.sort_values('ast_share')[['player', 'role_index'] + cols].round(2).to_string())

print(f"\nTeam: {fgm_ast.sum() / fgm.sum():.1%} of made field goals assisted "
      f"(2PT {players_tab['fgm2_ast'].sum() / players_tab['fgm2'].sum():.1%}, "
      f"3PT {players_tab['fgm3_ast'].sum() / players_tab['fgm3'].sum():.1%})")

# %% 10. Unassisted baskets scored right after an offensive rebound
# A basket counts as "after an offensive rebound" when the last non-neutral event before it
# is an offensive rebound ('O') by the same team. The play-by-play does not log what happens
# in between (tip-in, dribbles, post move), so this measures second-chance baskets, not tip-ins.
FG_MADE = {'2FGM', '3FGM', 'LAYUPMD', 'DUNK'}
assisted_idx = set(assists['shot_idx'])


def previous_event(i):
    """Index of the last non-neutral event before i in the same game, or None."""
    j = i - 1
    while j >= 0 and games[j] == games[i]:
        if plays[j] not in NEUTRAL:
            return j
        j -= 1
    return None


rows = []
for i in np.where(np.isin(plays, list(FG_MADE)) & (teams == champion_id))[0]:
    if i in assisted_idx:
        continue
    j = previous_event(i)
    after_oreb = j is not None and plays[j] == 'O' and teams[j] == champion_id
    own_oreb = after_oreb and players[j] == players[i]
    rows.append((players[i], plays[i], after_oreb, own_oreb))

unassisted = pd.DataFrame(rows, columns=['player_id', 'shot_type', 'after_oreb', 'own_oreb'])
print(f"Unassisted made field goals, play by play: {len(unassisted)}, "
      f"box score minus linked assists: {int((fgm - fgm_ast).sum())}")

by_player = unassisted.groupby('player_id').agg(
    unassisted=('shot_type', 'size'),
    after_oreb=('after_oreb', 'sum'),
    own_oreb=('own_oreb', 'sum'),
)
by_player['after_oreb_share'] = by_player['after_oreb'] / by_player['unassisted']
by_player['own_oreb_share'] = by_player['own_oreb'] / by_player['unassisted']

rotation = rotation.drop(columns=[c for c in by_player.columns if c in rotation.columns]).join(by_player)
rotation[by_player.columns] = rotation[by_player.columns].fillna(0)
# Unassisted baskets that did not follow an offensive rebound, per PER_MINUTES minutes
rotation['created_rate'] = (rotation['unassisted'] - rotation['after_oreb']) / rotation['minutes'] * PER_MINUTES

print(rotation.sort_values('role_index')[
    ['player', 'role_index', 'unassisted', 'after_oreb', 'own_oreb', 'after_oreb_share',
     'unassisted_rate', 'created_rate']
].round(2).to_string())

print(f"\nTeam: {unassisted['after_oreb'].mean():.1%} of unassisted baskets came right after an offensive "
      f"rebound ({unassisted['own_oreb'].mean():.1%} after the scorer's own rebound)")

# %% 11. Figure 3: role in the assist network vs self-created baskets
# Self-created = unassisted made field goals that did not come right after an offensive rebound
team_created_rate = (len(unassisted) - unassisted['after_oreb'].sum()) / players_tab['minutes'].sum() * PER_MINUTES

fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
ax.set_facecolor(BG)

x_lim = 1
y_max = rotation['created_rate'].max() * 1.15
ax.axvline(0, ls='--', lw=1, color=GREY, zorder=1)
ax.axhline(team_created_rate, ls='--', lw=1, color=GREY, zorder=1)

plot_df = rotation.sort_values('minutes', ascending=False)   # small circles drawn last, on top
ax.scatter(plot_df['role_index'], plot_df['created_rate'],
           s=plot_df['minutes'] / plot_df['minutes'].max() * 900,
           c=plot_df['role_index'], cmap=ROLE_CMAP, vmin=-1, vmax=1,
           edgecolors=BG, linewidths=2, zorder=2)
texts = [ax.text(r.role_index, r.created_rate, r.surname, fontsize=10, color=NAVY)
         for r in rotation.itertuples()]
adjust_text(texts, ax=ax, expand=(1.3, 1.6), arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8))

corner = dict(fontsize=10, color=NAVY, alpha=0.7)
ax.text(0.97, y_max * 0.97, 'Pass more than they receive,\ncreate own baskets above average',
        ha='right', va='top', **corner)
ax.text(0.97, -y_max * 0.11, 'Pass more than they receive,\ncreate own baskets below average',
        ha='right', va='bottom', **corner)
ax.text(-0.97, y_max * 0.97, 'Receive more than they pass,\ncreate own baskets above average',
        ha='left', va='top', **corner)
ax.text(-0.97, -y_max * 0.11, 'Receive more than they pass,\ncreate own baskets below average',
        ha='left', va='bottom', **corner)
ax.text(-0.97, team_created_rate, f'Team average {team_created_rate:.2f}',
        ha='left', va='bottom', fontsize=9, color=NAVY, alpha=0.7)

ax.set_xlim(-x_lim, x_lim)
ax.set_ylim(-y_max * 0.13, y_max)
ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= y_max])
ax.spines['left'].set_bounds(0, y_max)
ax.set_xlabel('Role index:  finisher (-1)  to  creator (+1)', color=NAVY)
ax.set_ylabel(f'Self-created field goals per {PER_MINUTES} minutes\n(unassisted, excluding those right after an offensive rebound)',
              color=NAVY)
ax.set_title(f"{champion_name.title()} {season_label}: passing role and self-created baskets",
             color=NAVY, fontsize=15, loc='left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
for s in ['left', 'bottom']:
    ax.spines[s].set_color(GREY)
ax.tick_params(colors=NAVY)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "role_vs_self_creation.png"), dpi=200,
            facecolor=fig.get_facecolor(), pad_inches=0.3)
plt.show()
