# EuroLeague Network Analysis

Builds the **assist network** of a EuroLeague team from the play-by-play log: every assist is linked to the basket it created, giving a network of arrows from passer to scorer. The code measures who creates, who finishes and how spread out the passing is, first for the champion of a season and then for every team of that season's regular season.

**[Read the report](https://viare21.github.io/euroleague-network-analysis/report.html)** for the findings, the explanation of every metric and their interpretation. This README documents how the code works and how to run it.

## Data

Source: [Euroleague & Eurocup Datasets](https://www.kaggle.com/datasets/babissamothrakis/euroleague-datasets) (Kaggle). Three files are used.

| File | Columns used | Purpose |
|---|---|---|
| `euroleague_play_by_play.csv` | `game_id`, `season_code`, `number_of_play`, `team_id`, `player_id`, `play_type` | Ordered log of every event of every game. Assists (`AS`) are separate events, written next to the basket they created |
| `euroleague_box_score.csv` | `game_id`, `season_code`, `team_id`, `player_id`, `player`, `minutes`, `assists`, `two_points_made`, `three_points_made` | Official per-player statistics: minutes for the rates, assists for the validation, made field goals for the assisted share |
| `euroleague_header.csv` | `game_id`, `season_code`, `phase`, `team_id_a`, `team_id_b`, `team_a`, `team_b`, `score_a`, `score_b` | Phase of each game (to keep the regular season and find the Final Four) and final scores (to find the champion) |

Scope of the current run: season `E2025` (2025-26). The champion script uses all 43 games of the champion (regular season, playoffs and Final Four). The comparison script uses the 380 regular season games, so every team has the same schedule (38 games).

## Project structure

```
euroleague-network-analysis/
├── euroleague-network-analysis.py   # script 1: assist network of the champion
├── team_comparison.py               # script 2: the same metrics for every team, regular season only
├── team_labels.csv                  # three-letter codes and short club names for the charts
├── images/                          # charts, created on the first run
├── report.html
└── README.md

csv_euroleague/                      # next to the project folder
├── euroleague_play_by_play.csv
├── euroleague_box_score.csv
└── euroleague_header.csv
```

| File | What it does |
|---|---|
| `euroleague-network-analysis.py` | Finds the champion of `SEASON`, links its assists to baskets, validates them against the box score, computes player metrics (rates, role index, HITS, PageRank, assisted share, baskets after an offensive rebound) and team metrics, and draws three charts |
| `team_comparison.py` | Repeats the linking for every team of the regular season, computes team metrics and draws two charts that place the champion against the league |
| `team_labels.csv` | One row per `team_id` with a three-letter `code` (scatter labels) and a short `name` without sponsors (dot plot labels). Teams missing from the file fall back to the play-by-play code and the official name |

The two scripts are independent: each one runs on its own.

## Settings

Constants at the top of the scripts:

| Constant | Default | Meaning |
|---|---|---|
| `SEASON` | `'E2025'` | Season to analyse (both scripts) |
| `PHASE` | `'REGULAR SEASON'` | Phase kept by `team_comparison.py` |
| `PER_MINUTES` | `30` | Rates are expressed per 30 minutes played |
| `MIN_SHARE` | `0.10` | A player enters the charts if he played at least 10% of the team's game minutes |
| `EDGE_SHARE` | `0.01` | An arrow is drawn in the network chart if the pair has at least 1% of the team's linked assists |
| `MAX_STEPS` | `6` | Maximum number of events walked when looking for the basket of an assist |

## How it works

### 1. Finding the champion

The Final Four has two semifinals, a final and (in most seasons) a third-place game. The final is the only Final Four game in which **both teams won another Final Four game** (their semifinal). The script looks for that game in the header and takes its winner. The rule does not depend on dates, so it also works for 2025-26, when the third-place game was not played.

### 2. Linking assists to baskets

An assist (`AS`) is an event of its own, with the passer in `player_id`. The scorer is in the basket event next to it. For every assist the script:

1. Walks **backwards** from the assist, skipping neutral events, and stops at the first other event
2. If that event is a made basket of the same team, the assist is linked to it. Made baskets are `2FGM`, `3FGM`, `LAYUPMD`, `DUNK` and `FTM`
3. Otherwise it repeats the walk **forwards**
4. If neither direction finds a basket within `MAX_STEPS` events, the assist is counted as `unmatched` and dropped

Neutral events are those that can sit between a basket and its assist without breaking the link: `IN`, `OUT` (substitutions), `RV` (foul received), `CM` (foul committed), `TOUT`, `TOUT_TV` (timeouts), `CCH`, `FV`, `AG`, and other `AS` events.

Details that matter:

- **Direction.** In the whole dataset 84% of assists are written right after their basket and 5% right before. Walking backwards first follows the main convention
- **Assists on free throws.** FIBA statistics can credit an assist when the pass leads to a shooting foul and free throws are made. These assists are linked to the made free throw (`FTM`) and kept in the network. They are left out of the assisted share of field goals (section 4), because the box score does not tie free throws to a pass
- **Self-assists.** An assist whose passer equals the scorer is a recording error and is dropped
- **Team rows.** The box score contains one row per team with the team totals (`player_id` equal to `team_id`). It is removed before any computation

### 3. Network and player metrics

The network is a `networkx.DiGraph`: one node per player, one directed edge per passer-scorer pair, with `weight` equal to the number of assists.

| Metric | Computation |
|---|---|
| Assists given and received | Out-strength and in-strength of the node: number of linked assists made and received |
| Rates | Count divided by minutes played, times `PER_MINUTES` |
| Role index | Assists given minus received, divided by their sum. From -1 (only receives) to +1 (only gives) |
| Hub and authority | `nx.hits(G, max_iter=1000)`, weighted by number of assists, normalised to sum to 1 |
| PageRank | `nx.pagerank(G, weight='weight')`, damping factor 0.85, sums to 1 |

Rate:

$$
\text{rate} = \frac{\text{count}}{\text{minutes played}} \times 30
$$

Role index:

$$
\text{role index} = \frac{\text{assists given} - \text{assists received}}{\text{assists given} + \text{assists received}}
$$

Players below `MIN_SHARE` of the team's game minutes stay in the network and in the team metrics, but are left out of the charts and of the player tables, because their rates are unstable. The team's game minutes are the sum of all players' minutes divided by 5 (174 minutes for the 2025-26 champion).

### 4. Assisted share and self-created baskets

For each player, from the box score and the linked assists:

$$
\text{assisted share} = \frac{\text{assisted 2PT made} + \text{assisted 3PT made}}{\text{2PT made} + \text{3PT made}}
$$

computed also separately for two-pointers and three-pointers. Team and league values are always pooled sums (total assisted baskets divided by total baskets), never averages of percentages.

Unassisted made field goals are then read from the play-by-play: every made field goal of the team that is not the target of a linked assist. For each one, the script looks at the **last non-neutral event before the shot**. If it is an offensive rebound (`O`) of the same team, the basket is flagged as `after_oreb`, and as `own_oreb` when the rebounder is the scorer. The play-by-play does not log what happens between rebound and shot (tip-in, dribbles, post move), so this flag identifies second-chance baskets, not tip-ins.

$$
\text{self-created rate} = \frac{\text{unassisted field goals made} - \text{those right after an offensive rebound}}{\text{minutes played}} \times 30
$$

### 5. Team metrics

Effective number of contributors, for any set of counts (assists given, assists received, minutes):

$$
N_{\text{eff}} = \frac{1}{\sum_i s_i^2}, \qquad s_i = \frac{x_i}{\sum_j x_j}
$$

where $x_i$ is the count of player $i$. Players with a count of zero are excluded. The script computes it for assists given (creators), assists received (finishers) and minutes played, then divides the first two by the third:

$$
\text{creators relative to rotation} = \frac{N_{\text{eff}}(\text{assists given})}{N_{\text{eff}}(\text{minutes})}
$$

and the same for finishers. It also reports the share of the team's assists made by the top passer and by the top passer-scorer pair.

### 6. Team comparison (`team_comparison.py`)

1. Keep the games whose header `phase` is `REGULAR SEASON` for `SEASON`
2. Link assists for all teams with the rules of section 2
3. For each team compute the metrics of sections 4 and 5
4. Print the table sorted by creators relative to rotation, the league values and the champion's rank
5. Draw the two comparison charts. League reference lines are the mean of the 20 teams for the ratios, and the pooled league value for the assisted share

## Data quality checks

| Check | Result (2025-26) |
|---|---|
| Assists linked to a basket, whole dataset | 98.5% |
| Champion: linked assists vs official box score assists | 894 of 920 (97.2%); 25 unmatched, 2 self-assists |
| Champion: players in the play-by-play missing from the box score | none |
| Champion: players with more assisted than made baskets | none |
| Champion: unassisted made field goals, play-by-play vs box score minus linked assists | 560 vs 556 |
| Regular season: games in header, play-by-play and box score | 380, 380, 380 |
| Regular season: linked vs official assists, per team | between 94.9% and 98.1% |

## Outputs

Charts are saved in `images/`. Each script also prints its tables in the console.

![Assist network](images/assist_network.png)

`assist_network.png`: assist network of the champion. Players of the rotation on a circle, creators at the top and finishers at the bottom, alternating left and right. Arrow width is the number of assists, node size the minutes, node colour the role index.

![Assists given vs received](images/given_vs_received.png)

`given_vs_received.png`: assists given and assisted baskets received per 30 minutes, with the diagonal where the two are equal.

![Passing role and self-created baskets](images/role_vs_self_creation.png)

`role_vs_self_creation.png`: role index against self-created field goals per 30 minutes, with the team average.

![Creators and finishers relative to rotation](images/teams_creators_vs_finishers.png)

`teams_creators_vs_finishers.png`: every team of the regular season, creators and finishers relative to rotation, champion highlighted.

![Assisted field goals by team](images/teams_assisted_share.png)

`teams_assisted_share.png`: share of made field goals that were assisted, by team, with the league value.

## How to run

1. Download the Kaggle dataset and put the three CSVs in a `csv_euroleague` folder next to the project folder. If your layout is different, change `DATA_DIR` at the top of each script
2. Put `team_labels.csv` in the project folder
3. Install the dependencies: `pip install pandas numpy matplotlib networkx adjustText`
4. Run `euroleague-network-analysis.py`, then `team_comparison.py`. Each one runs on its own in under a minute
5. To analyse another season, change `SEASON` in both scripts and add any new team to `team_labels.csv`

In Spyder the scripts can be run whole (F5) or cell by cell (F9). If `__file__` is not defined, they fall back to the current working directory, which must be the project folder.

## Limitations

- **Assists, not passes.** The play-by-play records only the last pass before a basket. Passes that lead to a miss, a turnover or another pass are invisible, so the network describes how baskets are created, not how the ball moves
- **Assist recording.** Assists are credited by the scorers at the game, with some subjectivity, and about 3% cannot be linked to a basket
- **One team, one season.** The champion's metrics come from 43 games and one roster. They describe that team and are not a model of what makes a team win
- **Second chances.** The offensive rebound flag cannot tell a tip-in from a post move after the rebound, and the self-created rate still includes unassisted transition baskets
- **Rotation threshold.** `MIN_SHARE` is a choice: it changes which players appear in the charts, not the team metrics

## Tools

Python, pandas, numpy, networkx, matplotlib, adjustText
