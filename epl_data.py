"""
epl_data.py - 英超 2026-27 数据采集
数据源：football-data.co.uk（历史/本季赛果+xG+赔率）、ESPN（最新赛果、榜单、射手/助攻榜）、The Odds API（英超实时赔率）
"""
import os, json, time, logging, urllib.request, urllib.error
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
EPL_DIR = os.path.join(DATA_DIR, "epl")
os.makedirs(EPL_DIR, exist_ok=True)

SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
CURRENT_SEASON = "2627"

ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "99459d111ea685ab723b0385811713be")
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/soccer/leagues/eng.1"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

# 统一队名：football-data.co.uk 简称为 canonical key
TEAM_CN = {
    "Arsenal": "阿森纳", "Aston Villa": "阿斯顿维拉", "Bournemouth": "伯恩茅斯", "Brentford": "布伦特福德",
    "Brighton": "布莱顿", "Chelsea": "切尔西", "Coventry": "考文垂", "Crystal Palace": "水晶宫",
    "Everton": "埃弗顿", "Fulham": "富勒姆", "Hull": "赫尔城", "Ipswich": "伊普斯维奇",
    "Leeds": "利兹联", "Liverpool": "利物浦", "Man City": "曼城", "Man United": "曼联",
    "Newcastle": "纽卡斯尔联", "Nott'm Forest": "诺丁汉森林", "Sunderland": "桑德兰", "Tottenham": "托特纳姆热刺",
}
TEAM_FULL = {
    "Arsenal": "Arsenal", "Aston Villa": "Aston Villa", "Bournemouth": "AFC Bournemouth", "Brentford": "Brentford",
    "Brighton": "Brighton & Hove Albion", "Chelsea": "Chelsea", "Coventry": "Coventry City",
    "Crystal Palace": "Crystal Palace", "Everton": "Everton", "Fulham": "Fulham", "Hull": "Hull City",
    "Ipswich": "Ipswich Town", "Leeds": "Leeds United", "Liverpool": "Liverpool", "Man City": "Manchester City",
    "Man United": "Manchester United", "Newcastle": "Newcastle United", "Nott'm Forest": "Nottingham Forest",
    "Sunderland": "Sunderland", "Tottenham": "Tottenham Hotspur",
}
NAME_ALIASES = {
    "AFC Bournemouth": "Bournemouth", "Brighton & Hove Albion": "Brighton", "Brighton and Hove Albion": "Brighton",
    "Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich", "Leeds United": "Leeds",
    "Manchester City": "Man City", "Manchester United": "Man United", "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest", "Nottm Forest": "Nott'm Forest", "Tottenham Hotspur": "Tottenham",
    "Wolverhampton Wanderers": "Wolves", "West Ham United": "West Ham", "Leicester City": "Leicester",
    "Norwich City": "Norwich", "Sheffield United": "Sheffield United", "Luton Town": "Luton",
    "Burnley": "Burnley", "Sheffield Utd": "Sheffield United", "Leeds Utd": "Leeds",
}


def canon(team):
    t = str(team).strip()
    return NAME_ALIASES.get(t, t)


def _get(url, timeout=20, headers=None):
    req = urllib.request.Request(url, headers=headers or UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_csv_season(season):
    path = os.path.join(EPL_DIR, f"E0_{season}.csv")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    url = f"https://football-data.co.uk/mmz4281/{season}/E0.csv"
    data = _get(url, timeout=30)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _parse_dates(series):
    return pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")


def load_season_csv(season):
    path = fetch_csv_season(season)
    df = pd.read_csv(path, encoding="utf-8-sig")
    keep = ["Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
            "HxG", "AxG", "HS", "AS", "HST", "AST", "AvgH", "AvgD", "AvgA", "B365H", "B365D", "B365A"]
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan
    df = df[keep].copy()
    df["date"] = _parse_dates(df["Date"])
    df["season"] = season
    df["home"] = df["HomeTeam"].map(canon)
    df["away"] = df["AwayTeam"].map(canon)
    df["hg"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["ag"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df["xg_h"] = pd.to_numeric(df["HxG"], errors="coerce")
    df["xg_a"] = pd.to_numeric(df["AxG"], errors="coerce")
    df["shots_h"] = pd.to_numeric(df["HS"], errors="coerce")
    df["shots_a"] = pd.to_numeric(df["AS"], errors="coerce")
    df["sot_h"] = pd.to_numeric(df["HST"], errors="coerce")
    df["sot_a"] = pd.to_numeric(df["AST"], errors="coerce")
    df["odds_h"] = pd.to_numeric(df["AvgH"], errors="coerce")
    df["odds_d"] = pd.to_numeric(df["AvgD"], errors="coerce")
    df["odds_a"] = pd.to_numeric(df["AvgA"], errors="coerce")
    df = df[df["hg"].notna() & df["ag"].notna() & df["date"].notna()].copy()
    df["result"] = np.where(df["hg"] > df["ag"], "H", np.where(df["hg"] == df["ag"], "D", "A"))
    df["source"] = "fd"
    return df


def fetch_espn_recent(since_date):
    """抓取 since_date（含）至今的 ESPN 完赛比分，用于补全 football-data CSV 的滞后"""
    today = datetime.now(timezone.utc).date()
    out = []
    d = since_date
    while d <= today:
        url = f"{ESPN_BASE}/scoreboard?dates={d.strftime('%Y%m%d')}"
        try:
            j = json.loads(_get(url, timeout=15))
            for e in j.get("events", []):
                comp = e["competitions"][0]
                if comp["status"]["type"]["state"] != "post":
                    continue
                cs = {c["homeAway"]: c for c in comp["competitors"]}
                h = cs.get("home"); a = cs.get("away")
                if not h or not a:
                    continue
                hs, as_ = h.get("score"), a.get("score")
                if hs is None or as_ is None:
                    continue
                out.append({
                    "date": pd.to_datetime(e["date"]).tz_convert(None).normalize(),
                    "home": canon(h["team"]["displayName"]),
                    "away": canon(a["team"]["displayName"]),
                    "hg": int(hs), "ag": int(as_),
                })
        except Exception as ex:
            log.warning(f"ESPN {d} 抓取失败: {ex}")
        d += timedelta(days=1)
    return out


def build_matches():
    frames = [load_season_csv(s) for s in SEASONS]
    hist = pd.concat(frames, ignore_index=True)

    # 补全当前赛季 CSV 截止日之后的 ESPN 最新赛果
    cur = hist[hist["season"] == CURRENT_SEASON]
    last_date = cur["date"].max().date()
    existing = set(zip(cur["home"], cur["away"], cur["date"].dt.strftime("%Y-%m-%d")))
    recent = fetch_espn_recent(last_date + timedelta(days=1))
    added = 0
    new_rows = []
    for m in recent:
        key = (m["home"], m["away"], m["date"].strftime("%Y-%m-%d"))
        if key in existing:
            continue
        # 防止重复（同一对阵本季已赛且日期相同）
        if any((r["home"] == m["home"] and r["away"] == m["away"] and r["date"] == m["date"]) for r in new_rows):
            continue
        new_rows.append({
            "Date": m["date"].strftime("%d/%m/%Y"), "Time": "", "HomeTeam": m["home"], "AwayTeam": m["away"],
            "FTHG": m["hg"], "FTAG": m["ag"], "FTR": "H" if m["hg"] > m["ag"] else ("D" if m["hg"] == m["ag"] else "A"),
            "HxG": np.nan, "AxG": np.nan, "HS": np.nan, "AS": np.nan, "HST": np.nan, "AST": np.nan,
            "AvgH": np.nan, "AvgD": np.nan, "AvgA": np.nan, "B365H": np.nan, "B365D": np.nan, "B365A": np.nan,
            "date": m["date"], "season": CURRENT_SEASON, "home": m["home"], "away": m["away"],
            "hg": m["hg"], "ag": m["ag"], "xg_h": np.nan, "xg_a": np.nan, "shots_h": np.nan, "shots_a": np.nan,
            "sot_h": np.nan, "sot_a": np.nan, "odds_h": np.nan, "odds_d": np.nan, "odds_a": np.nan,
            "result": "H" if m["hg"] > m["ag"] else ("D" if m["hg"] == m["ag"] else "A"),
            "source": "espn",
        })
        added += 1
    if new_rows:
        hist = pd.concat([hist, pd.DataFrame(new_rows)], ignore_index=True)
    hist = hist.sort_values(["date", "home"]).reset_index(drop=True)
    log.info(f"比赛数据: 共 {len(hist)} 场，当前赛季 {int((hist['season'] == CURRENT_SEASON).sum())} 场（ESPN 新增 {added} 场，最新日期 {hist['date'].max().date()}）")
    hist.to_csv(os.path.join(EPL_DIR, "epl_matches.csv"), index=False)
    return hist


def _devig(odds):
    """去水得到隐含概率"""
    inv = [1.0 / o if (o and o > 1) else 0 for o in odds]
    s = sum(inv)
    return [x / s for x in inv] if s > 0 else [1 / 3] * 3


def fetch_upcoming_odds():
    """The Odds API: 英超未开赛比赛 h2h 赔率（多博彩公司均值/最优）"""
    url = (f"{ODDS_API_BASE}/sports/soccer_epl/odds/?apiKey={ODDS_API_KEY}"
           f"&regions=uk,eu&markets=h2h&oddsFormat=decimal")
    raw = json.loads(_get(url, timeout=25))
    fixtures = []
    for e in raw:
        books = e.get("bookmakers", []) or []
        h_list, d_list, a_list = [], [], []
        best_h = best_d = best_a = 0.0
        for b in books:
            for mk in b.get("markets", []):
                if mk.get("key") != "h2h":
                    continue
                prices = {o["name"]: o["price"] for o in mk.get("outcomes", [])}
                ph = prices.get(e["home_team"]); pd_ = prices.get("Draw"); pa = prices.get(e["away_team"])
                if ph and pd_ and pa:
                    h_list.append(ph); d_list.append(pd_); a_list.append(pa)
                    best_h = max(best_h, ph); best_d = max(best_d, pd_); best_a = max(best_a, pa)
        if not h_list:
            continue
        avg_h, avg_d, avg_a = float(np.mean(h_list)), float(np.mean(d_list)), float(np.mean(a_list))
        imp = _devig([avg_h, avg_d, avg_a])
        fixtures.append({
            "event_id": e["id"],
            "commence_time": e["commence_time"],
            "home": canon(e["home_team"]),
            "away": canon(e["away_team"]),
            "home_name": e["home_team"], "away_name": e["away_team"],
            "books": len(h_list),
            "avg_odds": {"H": round(avg_h, 2), "D": round(avg_d, 2), "A": round(avg_a, 2)},
            "best_odds": {"H": round(best_h, 2), "D": round(best_d, 2), "A": round(best_a, 2)},
            "implied": {"H": round(imp[0], 4), "D": round(imp[1], 4), "A": round(imp[2], 4)},
        })
    fixtures.sort(key=lambda x: x["commence_time"])
    log.info(f"未开赛英超比赛: {len(fixtures)} 场")

    # 赔率历史快照
    hist_path = os.path.join(EPL_DIR, "epl_odds_history.json")
    history = {"snapshots": []}
    if os.path.exists(hist_path):
        try:
            history = json.load(open(hist_path))
        except Exception:
            pass
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snap = {"ts": now_iso, "events": {f["event_id"]: {"avg_odds": f["avg_odds"], "implied": f["implied"]} for f in fixtures}}
    history["snapshots"] = (history.get("snapshots", []) + [snap])[-40:]
    json.dump(history, open(hist_path, "w"), ensure_ascii=False, indent=1)

    # 为每场计算相对上一次快照的赔率变动
    prev_events = {}
    if len(history["snapshots"]) >= 2:
        prev_events = history["snapshots"][-2].get("events", {})
    for f in fixtures:
        p = prev_events.get(f["event_id"])
        if p:
            f["drift"] = {k: round(f["implied"][k] - p["implied"].get(k, f["implied"][k]), 4) for k in ("H", "D", "A")}
        else:
            f["drift"] = None

    json.dump(fixtures, open(os.path.join(EPL_DIR, "epl_fixtures.json"), "w"), ensure_ascii=False, indent=1)
    return fixtures


def _parse_leader_line(s):
    # "M: 16, G: 15: A: 0" 或 "Matches: 16, Assists: 6"
    out = {}
    if not s:
        return out
    for part in s.replace(":", "|").split(","):
        pieces = [p.strip() for p in part.split("|") if p.strip()]
        # 处理 "G 15 | A 0" 这种被冒号拆开的情况
        for i in range(0, len(pieces) - 1, 2):
            k, v = pieces[i].strip(), pieces[i + 1].strip()
            if k in ("M", "Matches"):
                out["matches"] = int(float(v))
            elif k == "G":
                out["goals"] = int(float(v))
            elif k in ("A", "Assists"):
                out["assists"] = int(float(v))
    return out


def fetch_player_leaders():
    url = f"{ESPN_CORE}/seasons/2026/types/1/leaders"
    j = json.loads(_get(url, timeout=20))
    cats = {c["name"]: c for c in j.get("categories", [])}

    def leaders_of(cat):
        return cats.get(cat, {}).get("leaders", [])

    players = {}
    athlete_cache_path = os.path.join(EPL_DIR, "athletes_cache.json")
    acache = {}
    if os.path.exists(athlete_cache_path):
        try:
            acache = json.load(open(athlete_cache_path))
        except Exception:
            acache = {}

    def athlete_info(ref_url, team_ref):
        aid = ref_url.rstrip("/").split("/")[-1].split("?")[0]
        info = acache.get(aid)
        if not info:
            aj = json.loads(_get(ref_url, timeout=15))
            info = {
                "id": aid,
                "name": aj.get("displayName") or aj.get("fullName"),
                "pos": (aj.get("position") or {}).get("displayName", ""),
                "age": aj.get("age"),
                "country": aj.get("citizenship"),
            }
            acache[aid] = info
            time.sleep(0.08)
        tid = team_ref.rstrip("/").split("/")[-1].split("?")[0]
        info = dict(info)
        info["team_id"] = tid
        return info

    def get_player(l):
        ref = l["athlete"]["$ref"]
        aid = ref.rstrip("/").split("/")[-1].split("?")[0]
        if aid not in players:
            info = athlete_info(ref, l["team"]["$ref"])
            players[aid] = {
                "id": aid, "name": info["name"], "pos": info.get("pos", ""),
                "age": info.get("age"), "team_id": info.get("team_id", ""),
                "matches": 0, "goals": 0, "assists": 0, "shots": 0, "sot": 0,
            }
        return players[aid]

    for l in leaders_of("goalsLeaders"):
        p = get_player(l)
        parsed = _parse_leader_line(l.get("shortDisplayValue", ""))
        p["matches"] = max(p["matches"], parsed.get("matches", 0))
        p["goals"] = max(p["goals"], parsed.get("goals", 0))
        p["assists"] = max(p["assists"], parsed.get("assists", 0))
    for l in leaders_of("assistsLeaders"):
        p = get_player(l)
        parsed = _parse_leader_line(l.get("shortDisplayValue", ""))
        p["matches"] = max(p["matches"], parsed.get("matches", 0))
        p["goals"] = max(p["goals"], parsed.get("goals", 0))
        p["assists"] = max(p["assists"], parsed.get("assists", 0))
    for cat, key in (("totalShots", "shots"), ("shotsOnTarget", "sot")):
        for l in leaders_of(cat):
            try:
                p = get_player(l)
                p[key] = max(p[key], int(float(l.get("displayValue") or 0)))
            except Exception:
                pass

    json.dump(acache, open(athlete_cache_path, "w"), ensure_ascii=False, indent=1)

    # ESPN 队名 id → canonical
    teams_json = json.loads(_get(f"{ESPN_BASE}/teams", timeout=15))
    id2team = {}
    for t in teams_json["sports"][0]["leagues"][0]["teams"]:
        tt = t["team"]
        id2team[str(tt["id"])] = canon(tt["displayName"])

    plist = []
    for p in players.values():
        p["team"] = id2team.get(str(p["team_id"]), "")
        if not p["team"]:
            continue
        plist.append(p)
    plist.sort(key=lambda x: (-x["goals"], -x["assists"]))
    log.info(f"球员榜单: {len(plist)} 人（射手/助攻榜前 25 并集）")
    json.dump(plist, open(os.path.join(EPL_DIR, "epl_players.json"), "w"), ensure_ascii=False, indent=1)
    return plist


# 重点比赛复盘（每期可选一场已完赛比赛，用 ESPN 赛后数据拆解）
FEATURED_REVIEW = {
    "event_id": "401879194",
    "date": "2026-12-30",
    "home": "Aston Villa",
    "away": "Liverpool",
}


def _am_to_decimal(v):
    try:
        am = float(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if am == 0:
        return None
    return round(1 + 100 / abs(am) if am < 0 else 1 + am / 100, 3)


def _am_int(v):
    try:
        return int(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None


def _parse_review_odds(odds_list):
    src = None
    for o in odds_list:
        if o.get("moneyline") and o.get("provider", {}).get("name") == "DraftKings":
            src = o
            break
    if src is None:
        src = next((o for o in odds_list if o.get("moneyline")), None)
    if src is None:
        return None
    ml = src["moneyline"]

    def _side(key):
        out = {}
        for phase in ("open", "close"):
            am = _am_int(ml.get(key, {}).get(phase, {}).get("odds"))
            out[phase] = {"american": am, "decimal": _am_to_decimal(am)}
        return out

    total = src.get("total", {})
    spread = src.get("pointSpread", {})

    def _total(phase):
        line = None
        over = total.get("over", {}).get(phase, {})
        under = total.get("under", {}).get(phase, {})
        if over.get("line"):
            try:
                line = float(str(over["line"]).lstrip("oOuU"))
            except ValueError:
                line = None
        o_am, u_am = _am_int(over.get("odds")), _am_int(under.get("odds"))
        return {"line": line, "over_american": o_am, "under_american": u_am,
                "over_decimal": _am_to_decimal(o_am), "under_decimal": _am_to_decimal(u_am)}

    def _spread(phase):
        h = spread.get("home", {}).get(phase, {})
        a = spread.get("away", {}).get(phase, {})
        try:
            line = float(h.get("line"))
        except (TypeError, ValueError):
            line = None
        h_am, a_am = _am_int(h.get("odds")), _am_int(a.get("odds"))
        return {"line": line, "home_american": h_am, "away_american": a_am,
                "home_decimal": _am_to_decimal(h_am), "away_decimal": _am_to_decimal(a_am)}

    return {
        "provider": src.get("provider", {}).get("name", ""),
        "moneyline": {"H": _side("home"), "D": _side("draw"), "A": _side("away")},
        "total": {"open": _total("open"), "close": _total("close")},
        "spread": {"open": _spread("open"), "close": _spread("close")},
    }


def _parse_minute(display):
    import re as _re
    m = _re.search(r"(\d+)", str(display or ""))
    return int(m.group(1)) if m else None


def _parse_lineups(summary, side_by_name):
    """阵容（含阵型、首发/替补、球员技术统计）"""
    out = {}
    for t in summary.get("rosters", []):
        side = side_by_name.get(t.get("team", {}).get("displayName", ""))
        if side is None:
            continue
        players = []
        for p in t.get("roster", []):
            ath = p.get("athlete", {})
            st = {}
            for s in p.get("stats", []):
                try:
                    st[s.get("name")] = float(s.get("value"))
                except (TypeError, ValueError):
                    st[s.get("name")] = 0.0
            players.append({
                "name": ath.get("displayName", ""),
                "jersey": p.get("jersey"),
                "pos": p.get("position", {}).get("abbreviation", ""),
                "starter": bool(p.get("starter")),
                "subbed_in": bool(p.get("subbedIn")),
                "subbed_out": bool(p.get("subbedOut")),
                "appearances": st.get("appearances", 0),
                "goals": st.get("totalGoals", 0),
                "assists": st.get("goalAssists", 0),
                "shots": st.get("totalShots", 0),
                "sot": st.get("shotsOnTarget", 0),
                "saves": st.get("saves", 0),
                "conceded": st.get("goalsConceded", 0),
                "yellow": st.get("yellowCards", 0),
                "red": st.get("redCards", 0),
                "fouls": st.get("foulsCommitted", 0),
                "fouls_suffered": st.get("foulsSuffered", 0),
                "offsides": st.get("offsides", 0),
                "own_goals": st.get("ownGoals", 0),
            })
        out[side] = {"formation": t.get("formation"), "players": players}
    return out


def _parse_leaders(summary, side_by_name):
    """每队单项数据王：射门 / 准确传球 / 防守干预 / 扑救"""
    out = {}
    for t in summary.get("leaders", []):
        side = side_by_name.get(t.get("team", {}).get("displayName", ""))
        if side is None:
            continue
        cats = {}
        for cat in t.get("leaders", []):
            ld = (cat.get("leaders") or [None])[0]
            if not ld:
                continue
            try:
                val = float(ld.get("displayValue"))
            except (TypeError, ValueError):
                val = None
            stats = {}
            for s in ld.get("statistics", []):
                v = s.get("value")
                if v is None:
                    try:
                        v = float(s.get("displayValue"))
                    except (TypeError, ValueError):
                        v = None
                if v is not None:
                    try:
                        stats[s.get("name")] = float(v)
                    except (TypeError, ValueError):
                        pass
            cats[cat.get("name")] = {
                "name": ld.get("athlete", {}).get("displayName", ""),
                "value": val, "display": ld.get("displayValue", ""), "stats": stats,
            }
        out[side] = cats
    return out


def fetch_match_review(cfg=None):
    """抓取重点比赛的完赛数据：ESPN 赛前/收盘赔率、进球时间轴、球队技术统计（含 xG/xGA）、
    双方阵型与出场阵容、换人记录、球员数据王"""
    import re as _re
    cfg = cfg or FEATURED_REVIEW
    eid = cfg["event_id"]
    try:
        summary = json.loads(_get(f"{ESPN_BASE}/summary?event={eid}", timeout=20))
    except Exception as ex:
        log.warning(f"重点复盘抓取失败（沿用旧缓存）: {ex}")
        p = os.path.join(EPL_DIR, "epl_review.json")
        return json.load(open(p)) if os.path.exists(p) else None

    comp = summary["header"]["competitions"][0]
    cs = {c["homeAway"]: c for c in comp["competitors"]}
    home_name = cs["home"]["team"]["displayName"]
    away_name = cs["away"]["team"]["displayName"]
    home_id, away_id = str(cs["home"]["team"]["id"]), str(cs["away"]["team"]["id"])
    score = [int(cs["home"]["score"]), int(cs["away"]["score"])]
    side_by_name = {home_name: "home", away_name: "away"}

    odds = _parse_review_odds(summary.get("odds", []))

    # 球队技术统计：优先 core API（含 xG/xGA 数值），缺失回退 boxscore
    stat_keys = ["expectedGoals", "expectedGoalsConceded", "possessionPct", "totalShots", "shotsOnTarget",
                 "saves", "wonCorners", "blockedShots", "foulsCommitted", "yellowCards", "redCards",
                 "offsides", "accuratePasses", "totalPasses", "passPct"]

    def _team_stats(team_id):
        vals = {}
        try:
            j = json.loads(_get(f"{ESPN_CORE}/events/{eid}/competitions/{eid}/competitors/{team_id}/statistics", timeout=15))
            for cat in j.get("splits", {}).get("categories", []):
                for s in cat.get("stats", []):
                    if s.get("name") in stat_keys:
                        vals[s["name"]] = s.get("value")
        except Exception as ex:
            log.warning(f"ESPN 球队统计抓取失败 {team_id}: {ex}")
        for t in summary.get("boxscore", {}).get("teams", []):
            if str(t.get("team", {}).get("id")) == team_id:
                for s in t.get("statistics", []):
                    if s.get("name") in stat_keys and vals.get(s["name"]) is None:
                        v = s.get("value")
                        if v is None:
                            try:
                                v = float(s.get("displayValue"))
                            except (TypeError, ValueError):
                                v = None
                        vals[s["name"]] = v
        ap, tp = vals.get("accuratePasses"), vals.get("totalPasses")
        return {
            "xg": vals.get("expectedGoals"),
            "xga": vals.get("expectedGoalsConceded"),
            "possession": vals.get("possessionPct"),
            "shots": vals.get("totalShots"),
            "sot": vals.get("shotsOnTarget"),
            "saves": vals.get("saves"),
            "corners": vals.get("wonCorners"),
            "blocked": vals.get("blockedShots"),
            "fouls": vals.get("foulsCommitted"),
            "yellow": vals.get("yellowCards"),
            "red": vals.get("redCards"),
            "offsides": vals.get("offsides"),
            "accurate_passes": ap,
            "total_passes": tp,
            "pass_pct": round(ap / tp * 100, 1) if ap and tp else None,
        }

    stats = {"home": _team_stats(home_id), "away": _team_stats(away_id)}

    timeline = []
    cards = []
    substitutions = []
    run = [0, 0]
    for ev in summary.get("keyEvents", []):
        typ = ev.get("type", {}).get("type", "")
        label = ev.get("clock", {}).get("displayValue", "")
        minute = _parse_minute(label)
        if ev.get("scoringPlay"):
            tn = ev.get("team", {}).get("displayName", "")
            side = side_by_name.get(tn)
            if side is None:
                continue
            run[0 if side == "home" else 1] += 1
            parts = ev.get("participants", [])
            player = parts[0].get("athlete", {}).get("displayName", "") if parts else ""
            text = ev.get("text", "")
            am = _re.search(r"Assisted by ([^.]+)\.", text)
            assist = _re.sub(r" with a .*$", "", am.group(1).strip()) if am else None
            timeline.append({
                "type": "goal", "minute": minute, "label": label, "team": side,
                "player": player, "assist": assist,
                "header": ("header" in typ) or ("header" in text.lower()[:80]),
                "own_goal": ("own-goal" in typ),
                "score": run[:], "text": text,
            })
        elif typ in ("yellow-card", "red-card"):
            tn = ev.get("team", {}).get("displayName", "")
            text = ev.get("text", "")
            pm = _re.match(r"([^(]+)\(", text)
            cards.append({"type": "yellow" if typ == "yellow-card" else "red", "minute": minute,
                          "label": label, "team": side_by_name.get(tn), "player": pm.group(1).strip() if pm else ""})
        elif typ == "substitution":
            side = side_by_name.get(ev.get("team", {}).get("displayName", ""))
            parts = ev.get("participants", [])
            if side is None or len(parts) < 2:
                continue
            substitutions.append({
                "minute": minute, "label": label, "team": side,
                "in": parts[0].get("athlete", {}).get("displayName", ""),
                "out": parts[1].get("athlete", {}).get("displayName", ""),
            })
    timeline.sort(key=lambda g: g["minute"] or 0)
    substitutions.sort(key=lambda s: s["minute"] or 0)

    lineups_raw = _parse_lineups(summary, side_by_name)
    lineups = {side: (lineups_raw.get(side) or {}).get("players", []) for side in ("home", "away")}
    formations = {side: (lineups_raw.get(side) or {}).get("formation") for side in ("home", "away")}
    leaders = _parse_leaders(summary, side_by_name)

    venue = summary.get("gameInfo", {}).get("venue", {}).get("fullName")
    review = {
        "event_id": eid,
        "date": cfg["date"],
        "home": cfg["home"], "away": cfg["away"],
        "home_cn": TEAM_CN.get(cfg["home"], cfg["home"]), "away_cn": TEAM_CN.get(cfg["away"], cfg["away"]),
        "home_full": TEAM_FULL.get(cfg["home"], home_name), "away_full": TEAM_FULL.get(cfg["away"], away_name),
        "status": comp["status"]["type"]["description"],
        "venue": venue,
        "score": score,
        "odds": odds,
        "team_stats": stats,
        "timeline": timeline,
        "cards": cards,
        "formations": formations,
        "lineups": lineups,
        "substitutions": substitutions,
        "leaders": leaders,
    }
    json.dump(review, open(os.path.join(EPL_DIR, "epl_review.json"), "w"), ensure_ascii=False, indent=1)
    log.info(f"重点复盘数据: {review['home_cn']} {score[0]}-{score[1]} {review['away_cn']} · 进球 {len(timeline)} · 黄牌 {len(cards)} · 换人 {len(substitutions)} · 阵型 {formations}")
    return review


def collect_all():
    matches = build_matches()
    fixtures = fetch_upcoming_odds()
    players = fetch_player_leaders()
    review = fetch_match_review()
    return matches, fixtures, players, review


if __name__ == "__main__":
    collect_all()
