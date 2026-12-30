"""
epl_engine.py - 英超 2026-27 预测引擎（沿用世界杯项目的算法框架）
框架：Elo 评分 + 泊松/Dixon-Coles 攻防模型 + 机器学习集成(GB/RF/ET/LR) + 六智能体辩论与加权共识
      + 赔率价值分析 + 回测评估 + 蒙特卡洛冠军/前四/降级模拟 + 金靴/助攻王蒙特卡洛模拟
"""
import os, json, math, logging, pickle
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize

from sklearn.linear_model import PoissonRegressor, LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from epl_data import EPL_DIR, DATA_DIR, CURRENT_SEASON, TEAM_CN, TEAM_FULL

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
log = logging.getLogger(__name__)

HOME_ADV_ELO = 60.0
ELO_K = 22.0
ELO_SEASON_REGRESS = 0.25
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
TRAIN_SEASONS = ["2122", "2223", "2324", "2425", "2526"]
SIM_N = 20000
RNG_SEED = 20261220


# ---------------------------------------------------------------- features / elo
def compute_elo_features(df):
    df = df.sort_values(["date", "home"]).reset_index(drop=True)
    elo = defaultdict(lambda: 1500.0)
    team_hist = defaultdict(list)
    last_date = {}
    feats = []
    prev_season = None
    for _, r in df.iterrows():
        season = r["season"]
        if prev_season is not None and season != prev_season:
            for t in list(elo.keys()):
                elo[t] = 1500.0 + (elo[t] - 1500.0) * (1 - ELO_SEASON_REGRESS)
        prev_season = season
        h, a, d = r["home"], r["away"], r["date"]

        def state(team):
            ms = team_hist[team][-5:]
            if not ms:
                return 1.0, 1.4, 1.4, 7.0
            pts = sum(3 if m["gf"] > m["ga"] else (1 if m["gf"] == m["ga"] else 0) for m in ms) / len(ms)
            gf = sum(m["gf"] for m in ms) / len(ms)
            ga = sum(m["ga"] for m in ms) / len(ms)
            rest = (d - last_date[team]).days if team in last_date else 7
            return pts, gf, ga, float(min(max(rest, 1), 21))

        fh, fgh, gah, rh = state(h)
        fa, fga, gaa, ra = state(a)
        eh, ea = elo[h], elo[a]
        ediff = (eh + HOME_ADV_ELO) - ea
        feats.append({
            "elo_h": eh, "elo_a": ea, "elo_diff": ediff,
            "form_h": fh, "form_a": fa, "form_diff": fh - fa,
            "gf5_h": fgh, "ga5_h": gah, "gf5_a": fga, "ga5_a": gaa,
            "gd5_diff": (fgh - gah) - (fga - gaa),
            "rest_h": rh, "rest_a": ra, "rest_diff": rh - ra,
        })
        # elo update
        exp_h = 1.0 / (1.0 + 10 ** (-ediff / 400.0))
        s_h = 1.0 if r["hg"] > r["ag"] else (0.5 if r["hg"] == r["ag"] else 0.0)
        mult = 1.0 + 0.25 * min(abs(r["hg"] - r["ag"]), 3)
        k = ELO_K * mult
        elo[h] = eh + k * (s_h - exp_h)
        elo[a] = ea - k * (s_h - exp_h)
        team_hist[h].append({"gf": r["hg"], "ga": r["ag"]})
        team_hist[a].append({"gf": r["ag"], "ga": r["hg"]})
        last_date[h] = d
        last_date[a] = d

    fdf = pd.DataFrame(feats)
    out = pd.concat([df.reset_index(drop=True), fdf], axis=1)
    state_now = {"elo": dict(elo), "last_date": {k: v for k, v in last_date.items()}}
    return out, state_now, team_hist


def current_state_features(out, team, ref_date):
    elo = out.attrs.get("state_now", {}).get("elo", {}) if out.attrs else {}
    return None


def build_live_features(out, fixtures):
    """为未开赛比赛构造特征（基于所有已完赛数据的最新状态）"""
    df = out.sort_values(["date", "home"]).reset_index(drop=True)
    elo = defaultdict(lambda: 1500.0)
    team_hist = defaultdict(list)
    last_date = {}
    prev_season = None
    for _, r in df.iterrows():
        season = r["season"]
        if prev_season is not None and season != prev_season:
            for t in list(elo.keys()):
                elo[t] = 1500.0 + (elo[t] - 1500.0) * (1 - ELO_SEASON_REGRESS)
        prev_season = season
        h, a, d = r["home"], r["away"], r["date"]
        team_hist[h].append({"gf": r["hg"], "ga": r["ag"]})
        team_hist[a].append({"gf": r["ag"], "ga": r["hg"]})
        last_date[h] = d
        last_date[a] = d
        ediff = (elo[h] + HOME_ADV_ELO) - elo[a]
        exp_h = 1.0 / (1.0 + 10 ** (-ediff / 400.0))
        s_h = 1.0 if r["hg"] > r["ag"] else (0.5 if r["hg"] == r["ag"] else 0.0)
        k = ELO_K * (1.0 + 0.25 * min(abs(r["hg"] - r["ag"]), 3))
        elo[h] += k * (s_h - exp_h)
        elo[a] -= k * (s_h - exp_h)
    # 赛季内做一次轻微回归到当前赛季均值？不做，保持与历史一致

    def state(team, ref):
        ms = team_hist[team][-5:]
        if not ms:
            return 1.0, 1.4, 1.4, 7.0
        pts = sum(3 if m["gf"] > m["ga"] else (1 if m["gf"] == m["ga"] else 0) for m in ms) / len(ms)
        gf = sum(m["gf"] for m in ms) / len(ms)
        ga = sum(m["ga"] for m in ms) / len(ms)
        rest = (ref - last_date[team]).days if team in last_date else 7
        return pts, gf, ga, float(min(max(rest, 1), 21))

    rows = []
    for f in fixtures:
        ref = pd.to_datetime(f["commence_time"]).tz_convert(None).normalize()
        h, a = f["home"], f["away"]
        fh, fgh, gah, rh = state(h, ref)
        fa, fga, gaa, ra = state(a, ref)
        ediff = (elo[h] + HOME_ADV_ELO) - elo[a]
        rows.append({
            "elo_h": elo[h], "elo_a": elo[a], "elo_diff": ediff,
            "form_h": fh, "form_a": fa, "form_diff": fh - fa,
            "gf5_h": fgh, "ga5_h": gah, "gf5_a": fga, "ga5_a": gaa,
            "gd5_diff": (fgh - gah) - (fga - gaa),
            "rest_h": rh, "rest_a": ra, "rest_diff": rh - ra,
        })
    return pd.DataFrame(rows), dict(elo)


# ---------------------------------------------------------------- elo / poisson probs
def elo_probs(elo_diff):
    expected_h = 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))
    expected_a = 1.0 / (1.0 + 10 ** (elo_diff / 400.0))
    draw_base = 0.22 + 0.20 * (1.0 - min(abs(elo_diff), 800.0) / 800.0)
    draw_base = max(0.18, min(0.35, draw_base))
    rem = 1.0 - draw_base
    s = expected_h + expected_a
    return np.array([expected_h / s * rem, draw_base, expected_a / s * rem])


def fit_poisson_model(matches, ref_date, half_life=240.0, alpha=0.05):
    m = matches[matches["date"] < ref_date].copy()
    teams = sorted(set(matches["home"]) | set(matches["away"]))
    tix = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    n = len(m)
    if n == 0:
        return {"teams": teams, "tix": tix, "coef_attack": np.zeros(T), "coef_defense": np.zeros(T),
                "intercept": math.log(1.35), "home_adv": 0.15}
    w = np.exp(-((ref_date - m["date"]).dt.days.values.astype(float)) / half_life)
    w = np.clip(w, 0.05, 1.0)
    X = np.zeros((2 * n, 2 * T + 1))
    y = np.zeros(2 * n)
    sw = np.zeros(2 * n)
    hs = m["home"].map(tix).values
    as_ = m["away"].map(tix).values
    idx = np.arange(n)
    X[2 * idx, hs] = 1.0
    X[2 * idx, T + as_] = 1.0
    X[2 * idx, 2 * T] = 1.0
    y[2 * idx] = m["hg"].values
    sw[2 * idx] = w
    X[2 * idx + 1, as_] = 1.0
    X[2 * idx + 1, T + hs] = 1.0
    y[2 * idx + 1] = m["ag"].values
    sw[2 * idx + 1] = w
    reg = PoissonRegressor(alpha=alpha, max_iter=600)
    reg.fit(X, y, sample_weight=sw)
    coef = reg.coef_
    return {
        "teams": teams, "tix": tix,
        "coef_attack": coef[:T].copy(),
        "coef_defense": coef[T:2 * T].copy(),
        "intercept": float(reg.intercept_),
        "home_adv": float(coef[2 * T]),
    }


def poisson_lambdas(pm, home, away):
    tix = pm["tix"]
    if home not in tix or away not in tix:
        return 1.45, 1.15
    ah = pm["coef_attack"][tix[home]]
    dh = pm["coef_defense"][tix[home]]
    aa = pm["coef_attack"][tix[away]]
    da = pm["coef_defense"][tix[away]]
    lh = math.exp(pm["intercept"] + ah + da + pm["home_adv"])
    la = math.exp(pm["intercept"] + aa + dh)
    return float(np.clip(lh, 0.15, 4.5)), float(np.clip(la, 0.15, 4.5))


def score_matrix(lh, la, rho=-0.05, maxg=8):
    ph = poisson.pmf(np.arange(maxg + 1), lh)
    pa = poisson.pmf(np.arange(maxg + 1), la)
    M = np.outer(ph, pa)
    if rho != 0:
        M[0, 0] *= 1 - lh * la * rho
        M[1, 0] *= 1 + lh * rho
        M[0, 1] *= 1 + la * rho
        M[1, 1] *= 1 - rho
    M /= M.sum()
    return M


def poisson_probs(lh, la, rho=-0.05):
    M = score_matrix(lh, la, rho)
    pH = float(np.tril(M, -1).sum())
    pD = float(np.trace(M))
    pA = float(np.triu(M, 1).sum())
    i, j = np.unravel_index(np.argmax(M), M.shape)
    return np.array([pH, pD, pA]), (int(i), int(j)), M


# ---------------------------------------------------------------- ML ensemble
FEATURE_COLS = ["elo_diff", "form_h", "form_a", "form_diff", "gf5_h", "ga5_h", "gf5_a", "ga5_a",
                "gd5_diff", "rest_h", "rest_a", "rest_diff"]


def train_ml(out, seasons):
    tr = out[out["season"].isin(seasons) & out["result"].notna()].copy()
    y = tr["result"].map({"H": 0, "D": 1, "A": 2}).values
    X = tr[FEATURE_COLS].values
    models = {
        "GradientBoosting": GradientBoostingClassifier(n_estimators=220, max_depth=3, learning_rate=0.05,
                                                       subsample=0.9, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=25, max_features="sqrt",
                                               random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=25, max_features="sqrt",
                                           random_state=42, n_jobs=-1),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)),
    }
    weights = {"GradientBoosting": 0.30, "RandomForest": 0.25, "ExtraTrees": 0.25, "LogisticRegression": 0.20}
    fitted = {}
    for name, m in models.items():
        m.fit(X, y)
        fitted[name] = m
    return {"models": fitted, "weights": weights, "classes": [0, 1, 2]}


def ml_proba(ml, X):
    probs = None
    for name, m in ml["models"].items():
        p = m.predict_proba(X)
        # 对齐类别顺序
        full = np.zeros((len(X), 3))
        for i, c in enumerate(m.classes_):
            full[:, int(c)] = p[:, i]
        probs = full * ml["weights"][name] if probs is None else probs + full * ml["weights"][name]
    probs = np.clip(probs, 0.02, 0.96)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


# ---------------------------------------------------------------- agents
AGENT_META = [
    ("稳健派", "跟随基准模型，概率向均值收敛，追求低波动", "#2563eb"),
    ("激进派", "放大强弱差距，敢于对大热门给出高置信度", "#dc2626"),
    ("价值派", "对照市场赔率寻找被低估的方向", "#059669"),
    ("防守派", "提高平局权重，偏好低比分胶着场次", "#7c3aed"),
    ("数据派", "更倚重机器学习集成的判断", "#d97706"),
    ("爆冷派", "在势均力敌的对决中寻找冷门机会", "#db2777"),
]


def _norm(p):
    p = np.clip(np.asarray(p, dtype=float), 0.03, 0.95)
    return p / p.sum()


def agent_probs(name, base, mlp, pois, elop, market):
    """market: np.array(H,D,A) 去水后的市场隐含概率或 None"""
    if name == "稳健派":
        return _norm(0.78 * base + 0.22 * np.array([1 / 3, 1 / 3, 1 / 3]))
    if name == "激进派":
        return _norm(np.power(base, 1.35))
    if name == "价值派":
        mk = market if market is not None else np.array([1 / 3, 1 / 3, 1 / 3])
        return _norm(0.55 * base + 0.45 * mk)
    if name == "防守派":
        p = base.copy()
        p[1] += 0.06
        return _norm(p)
    if name == "数据派":
        return _norm(0.68 * mlp + 0.32 * base)
    if name == "爆冷派":
        p = base.copy()
        fav = int(np.argmax(p))
        dog = 1 if p[2] > p[1] else 2
        if fav == 0:
            dog = 2 if p[2] >= p[1] else 1
        elif fav == 2:
            dog = 0 if p[0] >= p[1] else 1
        else:
            dog = 0
        gap = p[fav] - p[dog]
        if gap < 0.30:
            boost = 0.09 * (1 - gap / 0.30)
            p[dog] += boost
        return _norm(p)
    return base


def agent_pick(probs):
    labels = ["H", "D", "A"]
    i = int(np.argmax(probs))
    return labels[i], float(probs[i]), probs


def agent_decision(name, base, mlp, pois, elop, market):
    """返回 (pick, prob_of_pick, display_probs)"""
    labels = ["H", "D", "A"]
    ap = agent_probs(name, base, mlp, pois, elop, market)
    if name == "价值派":
        if market is not None:
            edge = base - market
            if float(edge.max()) >= 0.03:
                i = int(np.argmax(edge))
                return labels[i], float(base[i]), ap
        i = int(np.argmax(ap))
        return labels[i], float(ap[i]), ap
    if name == "爆冷派":
        p = base
        fav = int(np.argmax(p))
        if fav == 0:
            dog = 2 if p[2] >= p[1] else 1
        elif fav == 2:
            dog = 0 if p[0] >= p[1] else 1
        else:
            dog = 0
        if p[fav] - p[dog] < 0.30:
            return labels[dog], float(p[dog] + 0.05), ap
        i = int(np.argmax(ap))
        return labels[i], float(ap[i]), ap
    if name == "防守派":
        if base[1] >= 0.22 and base[1] >= 0.60 * float(base.max()):
            return "D", float(ap[1]), ap
        i = int(np.argmax(ap))
        return labels[i], float(ap[i]), ap
    i = int(np.argmax(ap))
    return labels[i], float(ap[i]), ap


def load_agent_weights():
    path = os.path.join(EPL_DIR, "epl_agent_weights.json")
    if os.path.exists(path):
        try:
            return json.load(open(path))
        except Exception:
            pass
    w = {n: 1 / len(AGENT_META) for n, _, _ in AGENT_META}
    return {"round": 0, "weights": w, "history": []}


def save_agent_weights(data):
    json.dump(data, open(os.path.join(EPL_DIR, "epl_agent_weights.json"), "w"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- helpers
def devig_from_odds(row):
    oh, od, oa = row.get("odds_h"), row.get("odds_d"), row.get("odds_a")
    if pd.isna(oh) or pd.isna(od) or pd.isna(oa):
        return None
    inv = np.array([1 / oh, 1 / od, 1 / oa])
    return inv / inv.sum()


def fmt_odds(p):
    if p is None or p <= 0:
        return None
    return round(1.0 / p, 2)


def team_cn(t):
    return TEAM_CN.get(t, t)


def team_full(t):
    return TEAM_FULL.get(t, t)


# ---------------------------------------------------------------- tables & stats
def build_table(cur):
    teams = sorted(set(cur["home"]) | set(cur["away"]))
    rows = []
    for t in teams:
        hm = cur[cur["home"] == t]
        aw = cur[cur["away"] == t]
        ms = []
        for _, r in cur[(cur["home"] == t) | (cur["away"] == t)].sort_values("date").iterrows():
            is_h = r["home"] == t
            gf = r["hg"] if is_h else r["ag"]
            ga = r["ag"] if is_h else r["hg"]
            res = "W" if gf > ga else ("D" if gf == ga else "L")
            ms.append((r["date"], gf, ga, res, is_h, r))
        w = sum(1 for m in ms if m[3] == "W")
        d = sum(1 for m in ms if m[3] == "D")
        l = sum(1 for m in ms if m[3] == "L")
        gf = sum(m[1] for m in ms)
        ga = sum(m[2] for m in ms)
        pts = 3 * w + d
        xg_s = [m[5]["xg_h"] if m[4] else m[5]["xg_a"] for m in ms if pd.notna(m[5]["xg_h"] if m[4] else m[5]["xg_a"])]
        xga_s = [m[5]["xg_a"] if m[4] else m[5]["xg_h"] for m in ms if pd.notna(m[5]["xg_a"] if m[4] else m[5]["xg_h"])]
        n_x = len(xg_s)
        form = [m[3] for m in ms[-5:]]
        hw = sum(1 for m in ms if m[4] and m[3] == "W")
        hd = sum(1 for m in ms if m[4] and m[3] == "D")
        hl = sum(1 for m in ms if m[4] and m[3] == "L")
        aw_ = sum(1 for m in ms if (not m[4]) and m[3] == "W")
        ad = sum(1 for m in ms if (not m[4]) and m[3] == "D")
        al = sum(1 for m in ms if (not m[4]) and m[3] == "L")
        rows.append({
            "team": t, "cn": team_cn(t), "full": team_full(t),
            "played": len(ms), "won": w, "drawn": d, "lost": l,
            "gf": gf, "ga": ga, "gd": gf - ga, "pts": pts,
            "ppg": round(pts / max(len(ms), 1), 2),
            "xg": round(sum(xg_s), 2) if n_x else None,
            "xga": round(sum(xga_s), 2) if n_x else None,
            "xg_pg": round(sum(xg_s) / n_x, 2) if n_x else None,
            "xga_pg": round(sum(xga_s) / n_x, 2) if n_x else None,
            "xgd_pg": round((sum(xg_s) - sum(xga_s)) / n_x, 2) if n_x else None,
            "xg_matches": n_x,
            "form": form,
            "home": {"w": hw, "d": hd, "l": hl, "pts": 3 * hw + hd},
            "away": {"w": aw_, "d": ad, "l": al, "pts": 3 * aw_ + ad},
        })
    rows.sort(key=lambda x: (-x["pts"], -x["gd"], -x["gf"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows


def points_progression(cur, teams_top):
    """每个队按已赛场次累计积分曲线"""
    series = {}
    for t in teams_top:
        ms = cur[(cur["home"] == t) | (cur["away"] == t)].sort_values("date")
        pts = 0
        arr = [0]
        for _, r in ms.iterrows():
            gf = r["hg"] if r["home"] == t else r["ag"]
            ga = r["ag"] if r["home"] == t else r["hg"]
            pts += 3 if gf > ga else (1 if gf == ga else 0)
            arr.append(pts)
        series[t] = arr
    return series


# ---------------------------------------------------------------- 重点比赛复盘
def live_win_probs(lh, la, hg, ag, minute, total_min=90.0):
    """按赛前泊松预期进球，线性折算剩余时间，计算当前比分下的实时胜平负概率"""
    rem = max(total_min - minute, 0.0) / total_min
    if rem <= 0:
        return np.array([1.0 if hg > ag else 0.0, 1.0 if hg == ag else 0.0, 1.0 if hg < ag else 0.0])
    maxg = 8
    ph = poisson.pmf(np.arange(maxg + 1), lh * rem)
    pa = poisson.pmf(np.arange(maxg + 1), la * rem)
    M = np.outer(ph, pa)
    fh = hg + np.arange(maxg + 1)[:, None]
    fa = ag + np.arange(maxg + 1)[None, :]
    return np.array([float(M[fh > fa].sum()), float(M[fh == fa].sum()), float(M[fh < fa].sum())])


def _devig3(dec):
    inv = np.array([1.0 / d for d in dec])
    return (inv / inv.sum()), inv


POS_ZH = {
    "G": "门将", "GK": "门将",
    "CD-L": "中卫", "CD-R": "中卫", "CD": "中卫", "CB": "中卫",
    "LB": "左后卫", "RB": "右后卫", "LWB": "左翼卫", "RWB": "右翼卫",
    "AM": "前腰", "AM-L": "左边锋", "AM-R": "右边锋", "AM-C": "前腰",
    "LM": "左中场", "RM": "右中场", "CM": "中场", "CM-L": "中场", "CM-R": "中场", "DM": "后腰",
    "F": "中锋", "ST": "中锋", "CF": "中锋", "LW": "左边锋", "RW": "右边锋",
    "SUB": "替补",
}


def build_coach_review(review, goals, trajectory, home, away, score):
    """教练战术复盘：阵型、换人时机与效果、球员表现——全部由赛后数据推导"""
    formations = review.get("formations") or {}
    lineups = review.get("lineups") or {}
    subs_raw = review.get("substitutions") or []
    leaders = review.get("leaders") or {}
    if not formations or not lineups or not any(lineups.values()):
        return None
    goals = sorted(goals, key=lambda g: g.get("minute") or 0)

    def prob_at(side, m):
        pt = trajectory[min(max(int(m), 0), 90)]
        return float(pt["h"] if side == "home" else pt["a"])

    # 每个进球的性质：首开纪录 / 扳平比分 / 反超比分 / 制胜球 / 再度领先 / 扩大比分 / 破门
    runs = [0, 0]
    goal_kind = {}
    for i, g in enumerate(goals):
        side = g.get("team")
        sc = g.get("score") or runs[:]
        before = runs[:]
        gf_b, ga_b = (before[0], before[1]) if side == "home" else (before[1], before[0])
        gf, ga = (sc[0], sc[1]) if side == "home" else (sc[1], sc[0])
        if gf_b == 0 and ga_b == 0:
            kind = "首开纪录"
        elif gf == ga and gf_b < ga_b:
            kind = "扳平比分"
        elif gf == ga + 1 and gf_b < ga_b:
            kind = "反超比分"
        elif gf == ga + 1 and gf_b == ga_b:
            other = "away" if side == "home" else "home"
            later_other = any(x.get("team") == other for x in goals[i + 1:])
            gf_f, ga_f = (score[0], score[1]) if side == "home" else (score[1], score[0])
            kind = "制胜球" if (not later_other and gf_f > ga_f) else "再度领先"
        elif gf > ga + 1:
            kind = "扩大比分"
        else:
            kind = "破门"
        goal_kind[(g.get("player"), g.get("minute"))] = kind
        runs = list(sc)

    by_team = {}
    for side in ("home", "away"):
        other = "away" if side == "home" else "home"
        team_cn = home if side == "home" else away
        side_subs = sorted([s for s in subs_raw if s.get("team") == side], key=lambda s: s.get("minute") or 0)
        side_goals = [g for g in goals if g.get("team") == side]
        other_goals = [g for g in goals if g.get("team") == other]

        # ---- 换人明细：当时比分、本队实时胜率、随后 15 分钟变化
        subs_out = []
        for s in side_subs:
            m = s.get("minute") or 0
            st = [0, 0]
            for g in goals:
                if (g.get("minute") or 0) <= m and g.get("score"):
                    st = list(g["score"])
            gf, ga = (st[0], st[1]) if side == "home" else (st[1], st[0])
            state = "领先" if gf > ga else ("平局" if gf == ga else "落后")
            m2 = min(m + 15, 90)
            p0, p1 = prob_at(side, m), prob_at(side, m2)
            subs_out.append({
                "minute": m, "window_end": m2, "label": s.get("label") or f"{m}'",
                "in": s.get("in", ""), "out": s.get("out", ""),
                "score": st, "state": state,
                "state_cn": f"{st[0]}-{st[1]} {state}",
                "p_team_at": round(p0, 1), "p_team_15": round(p1, 1),
                "delta_15_pp": round(p1 - p0, 1),
            })
        first_sub = subs_out[0]["minute"] if subs_out else None
        st_counts = {k: sum(1 for s in subs_out if s["state"] == k) for k in ("领先", "平局", "落后")}

        sub_names = {s["in"] for s in subs_out}
        sub_goals = [g for g in side_goals if g.get("player") in sub_names]
        sub_assists = [g for g in side_goals if g.get("assist") in sub_names]
        next_goal = next_other_goal = None
        if first_sub is not None:
            next_goal = next((g for g in side_goals if (g.get("minute") or 0) > first_sub), None)
            next_other_goal = next((g for g in other_goals if (g.get("minute") or 0) > first_sub), None)

        # ---- 球员出场时间（由换人记录反推）
        mins_by_player = {}
        for p in lineups.get(side, []):
            nm = p.get("name")
            if p.get("starter"):
                if p.get("subbed_out"):
                    ev = next((x for x in subs_raw if x.get("team") == side and x.get("out") == nm), None)
                    mins_by_player[nm] = (ev.get("minute") or 90) if ev else 90
                else:
                    mins_by_player[nm] = 90
            elif p.get("subbed_in"):
                ev = next((x for x in subs_raw if x.get("team") == side and x.get("in") == nm), None)
                mins_by_player[nm] = max(1, 90 - (ev.get("minute") or 90)) if ev else 1
            else:
                mins_by_player[nm] = 0

        leaders_side = leaders.get(side) or {}

        def _leader(cat):
            e = leaders_side.get(cat)
            return e if isinstance(e, dict) else None

        def _leader_val(cat, stat):
            e = _leader(cat)
            if not e:
                return None
            v = (e.get("stats") or {}).get(stat)
            if v is None:
                v = e.get("value")
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        max_def = _leader_val("defensiveInterventions", "defensiveInterventions") or 0.0
        max_pass = _leader_val("accuratePasses", "accuratePasses") or 0.0
        max_saves = _leader_val("saves", "saves") or 0.0

        players = []
        for p in lineups.get(side, []):
            nm = p.get("name")
            mins = mins_by_player.get(nm, 0)
            if not p.get("appearances") or mins <= 0:
                continue
            pos = p.get("pos") or ""
            is_gk = pos in ("G", "GK")
            e_def = _leader("defensiveInterventions")
            e_pass = _leader("accuratePasses")
            e_shot = _leader("totalShots")
            def_int = _leader_val("defensiveInterventions", "defensiveInterventions") if e_def and e_def.get("name") == nm else None
            acc_pass = _leader_val("accuratePasses", "accuratePasses") if e_pass and e_pass.get("name") == nm else None
            xg = _leader_val("totalShots", "expectedGoals") if e_shot and e_shot.get("name") == nm else None

            # 表现评分（仅用于队内排序）：进球/助攻权重最高，门将看扑救
            if is_gk:
                perf = p["saves"] * 2.5 - p["conceded"] * 2.0 + (1.0 if p["saves"] >= 4 else 0.0)
            else:
                perf = (p["goals"] * 8.0 + p["assists"] * 5.0 + p["sot"] * 1.5 + p["shots"] * 0.6
                        + p["fouls_suffered"] * 0.3 - p["yellow"] * 1.2 - p["red"] * 5.0
                        - min(p["fouls"], 4) * 0.3)
            if acc_pass:
                perf += acc_pass * 0.05
            if def_int:
                perf += def_int * 0.45
            if xg:
                perf += xg * 2.0

            # 表现评语
            parts = []
            my_goals = [g for g in side_goals if g.get("player") == nm]
            if len(my_goals) >= 2:
                gk = "、".join(
                    f"{g.get('minute')}' {('头球' if g.get('header') else '')}{goal_kind.get((nm, g.get('minute')), '破门')}"
                    for g in my_goals)
                parts.append(f"梅开二度（{gk}；{int(p['shots'])} 射 {int(p['sot'])} 正）")
            elif len(my_goals) == 1:
                g0 = my_goals[0]
                kd = goal_kind.get((nm, g0.get("minute")), "破门")
                how = "头球" if g0.get("header") else ""
                parts.append(f"第 {g0.get('minute')}' 分钟{how}{kd}（{int(p['shots'])} 射 {int(p['sot'])} 正）")
            if p["assists"]:
                parts.append("送出 1 次助攻" if p["assists"] == 1 else f"送出 {int(p['assists'])} 次助攻")
            if is_gk:
                c = int(p["conceded"])
                save_txt = f"{int(p['saves'])} 次扑救"
                if p["saves"] >= max_saves and max_saves > 0:
                    save_txt += "（全场最多）"
                parts.append(save_txt + ("、零封对手" if c == 0 else f"、失 {c} 球"))
            elif not my_goals and p.get("shots"):
                parts.append(f"{int(p['shots'])} 射 {int(p['sot'])} 正")
            if def_int and def_int >= max_def and max_def > 0:
                parts.append(f"防守干预 {int(def_int)} 次（全场最高）")
            if acc_pass and acc_pass >= max_pass and max_pass > 0:
                parts.append(f"准确传球 {int(acc_pass)} 次（全场最高）")
            if p["yellow"]:
                parts.append("染黄" + ("后被换下" if p.get("subbed_out") else ""))
            if p["red"]:
                parts.append("被红牌罚下")
            note = "，".join(parts) + "。" if parts else f"出场 {int(mins)} 分钟。"

            tags = []
            if p["goals"]:
                tags.append({"label": f"{int(p['goals'])} 球", "cls": "g"})
            if p["assists"]:
                tags.append({"label": f"{int(p['assists'])} 助", "cls": "a"})
            if is_gk:
                tags.append({"label": f"扑救 {int(p['saves'])}", "cls": ""})
            elif p["shots"]:
                tags.append({"label": f"射门 {int(p['shots'])}", "cls": ""})
            if def_int and def_int >= max_def and max_def > 0:
                tags.append({"label": f"防守 {int(def_int)}", "cls": ""})
            if acc_pass and acc_pass >= max_pass and max_pass > 0:
                tags.append({"label": f"传球 {int(acc_pass)}", "cls": ""})
            if p["yellow"]:
                tags.append({"label": "黄牌", "cls": "card"})
            if p["red"]:
                tags.append({"label": "红牌", "cls": "card"})

            players.append({
                "name": nm, "pos": pos, "pos_zh": POS_ZH.get(pos, pos or "球员"),
                "minutes": int(mins), "starter": bool(p.get("starter")),
                "subbed_in": bool(p.get("subbed_in")), "subbed_out": bool(p.get("subbed_out")),
                "goals": int(p["goals"]), "assists": int(p["assists"]),
                "shots": int(p["shots"]), "sot": int(p["sot"]),
                "saves": int(p["saves"]), "conceded": int(p["conceded"]),
                "yellow": int(p["yellow"]), "red": int(p["red"]),
                "def_int": None if def_int is None else int(def_int),
                "accurate_passes": None if acc_pass is None else int(acc_pass),
                "perf": round(float(perf), 1), "tags": tags, "line": note,
            })
        players.sort(key=lambda x: (-x["perf"], -x["minutes"]))
        standouts = players[:5]

        # ---- 调整解读（规则化生成）
        notes = []
        f_side, f_other = formations.get(side), formations.get(other)
        if f_side and f_other:
            if f_side == f_other:
                notes.append(f"与对手同排 {f_side} 阵型，前后场对位镜像。")
            else:
                notes.append(f"排出 {f_side} 阵型，对手为 {f_other}。")
        late_trail = [s for s in subs_out if s["state"] == "落后" and s["minute"] >= 85]
        lead_subs = [s for s in subs_out if s["state"] == "领先"]
        key_seq = None
        if not subs_out:
            notes.append("全场未做换人，沿用首发十一人完成比赛。")
        else:
            strat = "、".join(f"{k}时 {v} 人" for k, v in (("领先", st_counts["领先"]), ("平局", st_counts["平局"]), ("落后", st_counts["落后"])) if v)
            notes.append(f"第 {first_sub}' 分钟首次换人，全场共换 {len(subs_out)} 人（{strat}）。")
            if sub_goals:
                notes.append("替补登场后直接取得进球。")
            elif sub_assists:
                notes.append("替补登场后送出助攻。")
            if next_goal and next_goal["minute"] - first_sub <= 15:
                d = next_goal["minute"] - first_sub
                kd = goal_kind.get((next_goal.get("player"), next_goal.get("minute")), "破门")
                how = "头球" if next_goal.get("header") else ""
                notes.append(f"首次调整后 {d} 分钟（第 {next_goal['minute']}'），{next_goal.get('player')} {how}{kd}。")
                key_seq = f"{team_cn}第 {first_sub}' 调整后 {d} 分钟由 {next_goal.get('player')} {how}{kd}"
            elif next_other_goal and next_other_goal["minute"] - first_sub <= 15:
                d = next_other_goal["minute"] - first_sub
                notes.append(f"首次调整后 {d} 分钟（第 {next_other_goal['minute']}'）被 {next_other_goal.get('player')} 破门。")
                key_seq = f"{team_cn}第 {first_sub}' 调整后 {d} 分钟被 {next_other_goal.get('player')} 破门"
            if late_trail:
                notes.append(f"落后之后直到第 {late_trail[0]['minute']}' 分钟才再次换人，留给替补的时间仅约 {max(0, 90 - late_trail[0]['minute'])} 分钟。")
            if lead_subs:
                outs = "、".join(s["out"] for s in lead_subs[:3])
                notes.append(f"领先后的 {len(lead_subs)} 次换人（换下 {outs}）以控场与体能保护为主。")

        final_gf, final_ga = (score[0], score[1]) if side == "home" else (score[1], score[0])
        final_state = "领先" if final_gf > final_ga else ("平局" if final_gf == final_ga else "落后")
        if sub_goals or sub_assists:
            verdict, vcls = "替补直接参与进球", "good"
        elif next_goal and first_sub is not None and next_goal["minute"] - first_sub <= 15:
            verdict, vcls = "换人后迅速打开局面", "good"
        elif late_trail and final_state == "落后":
            verdict, vcls = "落后时调整偏晚，未能追回", "miss"
        elif final_state == "领先":
            verdict, vcls = "领先后以稳守控场为主", "good"
        elif final_state == "平局":
            verdict, vcls = "调整未能打破均势", "warn"
        else:
            verdict, vcls = "调整未见成效", "warn"

        by_team[side] = {
            "team": team_cn,
            "formation": formations.get(side),
            "sub_count": len(subs_out),
            "first_sub": first_sub,
            "state_counts": st_counts,
            "subs": subs_out,
            "standouts": standouts,
            "notes": notes,
            "key_seq": key_seq,
            "verdict": verdict,
            "verdict_cls": vcls,
            "final_state": final_state,
        }

    # ---- 总体解读
    summary = []
    fh, fa = formations.get("home"), formations.get("away")
    if fh and fa:
        if fh == fa:
            summary.append(f"双方主帅均以 {fh} 开场，阵型完全对位。")
        else:
            summary.append(f"{home}排出 {fh}，{away}排出 {fa}，阵型正面对话。")

    def _sub_line(t, name):
        if not t["sub_count"]:
            return f"{name}全场未换人"
        return f"{name}第 {t['first_sub']}' 分钟首次调整、共换 {t['sub_count']} 人"

    summary.append("换人节奏：" + _sub_line(by_team["home"], home) + "；" + _sub_line(by_team["away"], away) + "。")
    seqs = [t["key_seq"] for t in (by_team["home"], by_team["away"]) if t.get("key_seq")]
    if seqs:
        summary.append("关键转折：" + "；".join(seqs) + "。")
    pl_segs = []
    for name, t in ((home, by_team["home"]), (away, by_team["away"])):
        if t["standouts"]:
            sp = t["standouts"][0]
            pl_segs.append(f"{name} {sp['name']}——{sp['line'].rstrip('。')}")
    if pl_segs:
        summary.append("球员表现：" + "；".join(pl_segs) + "。")

    return {
        "formations": {"home": fh, "away": fa},
        "by_team": by_team,
        "summary": summary,
    }


def build_featured_review(review, bt_rows, cur):
    if not review:
        return None
    match = next((r for r in bt_rows if r["date"] == review["date"]
                  and r["home"] == review["home"] and r["away"] == review["away"]), None)
    if match is None:
        log.warning("重点复盘比赛未在回测样本中找到，跳过")
        return None
    home, away = review["home_cn"], review["away_cn"]
    score = review["score"]
    result = "H" if score[0] > score[1] else ("D" if score[0] == score[1] else "A")
    labels = {"H": "主胜", "D": "平局", "A": "客胜"}

    lh, la = match["lh"], match["la"]
    model_probs = np.array(match["probs"])
    model_pred = match["pred"]
    actual_idx = ["H", "D", "A"].index(result)
    model_idx = ["H", "D", "A"].index(model_pred)

    # 与预测结果一致的比分（而非泊松矩阵原始最大概率比分）
    _, _, M = poisson_probs(lh, la)
    n = M.shape[0]
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mask = (ii > jj) if model_idx == 0 else ((ii == jj) if model_idx == 1 else (ii < jj))
    si, sj = map(int, np.unravel_index(np.argmax(np.where(mask, M, 0.0)), M.shape))

    # ---- 赛前赔率（开盘 → 收盘）
    odds = review.get("odds") or {}
    ml = odds.get("moneyline", {})
    dec_open = [ml.get(k, {}).get("open", {}).get("decimal") for k in ("H", "D", "A")]
    dec_close = [ml.get(k, {}).get("close", {}).get("decimal") for k in ("H", "D", "A")]
    odds_out = None
    if all(dec_open) and all(dec_close):
        dg_open, raw_open = _devig3(dec_open)
        dg_close, raw_close = _devig3(dec_close)
        total = odds.get("total", {})
        spread = odds.get("spread", {})
        odds_out = {
            "provider": odds.get("provider", ""),
            "outcomes": [
                {"key": k, "label": labels[k],
                 "open_decimal": dec_open[i], "close_decimal": dec_close[i],
                 "open_american": ml[k]["open"]["american"], "close_american": ml[k]["close"]["american"],
                 "open_implied": round(float(raw_open[i]) * 100, 1),
                 "close_implied": round(float(raw_close[i]) * 100, 1),
                 "open_devig": round(float(dg_open[i]) * 100, 1),
                 "close_devig": round(float(dg_close[i]) * 100, 1),
                 "drift_pp": round(float(dg_close[i] - dg_open[i]) * 100, 1),
                 "model_prob": round(float(model_probs[i]) * 100, 1),
                 "model_gap_pp": round(float(model_probs[i] - dg_close[i]) * 100, 1)}
                for i, k in enumerate(("H", "D", "A"))
            ],
            "total": total, "spread": spread,
        }

    market_close_devig = np.array([o["close_devig"] / 100 for o in odds_out["outcomes"]]) if odds_out else None
    market_pred = ["H", "D", "A"][int(market_close_devig.argmax())] if market_close_devig is not None else None

    # ---- 命中情况
    checks = [
        {"name": "胜平负", "pick": f"{labels[model_pred]}（模型 {model_probs[model_idx]*100:.1f}%）",
         "actual": f"{labels[result]}", "hit": model_pred == result},
    ]
    if odds_out:
        checks.append({"name": f"让球 {home} {odds_out['spread']['close']['line']:+.1f}",
                       "pick": f"赔率 {odds_out['spread']['close']['home_decimal']:.2f}",
                       "actual": f"{home}净胜 {score[0]-score[1]} 球",
                       "hit": bool(score[0] - score[1] > -odds_out['spread']['close']['line'])})
        tot_c = odds_out["total"]["close"]
        total_goals = score[0] + score[1]
        if tot_c.get("line"):
            under_hit = total_goals < tot_c["line"]
            checks.append({"name": f"大小球 {tot_c['line']} 球",
                           "pick": f"小球 {tot_c['under_decimal']:.2f}",
                           "actual": f"总进球 {total_goals}", "hit": bool(under_hit)})
    hit = {
        "model_pred": model_pred, "model_pred_zh": labels[model_pred],
        "model_prob": round(float(model_probs[model_idx]) * 100, 1),
        "pred_score": [si, sj], "actual_score": score,
        "actual_result": result, "actual_result_zh": labels[result],
        "model_hit": bool(model_pred == result),
        "score_hit": bool([si, sj] == score),
        "market_pred": market_pred,
        "market_prob_actual": None if market_close_devig is None else round(float(market_close_devig[actual_idx]) * 100, 1),
        "model_prob_actual": round(float(model_probs[actual_idx]) * 100, 1),
        "edge_pp": None if market_close_devig is None else round(float(model_probs[actual_idx] - market_close_devig[actual_idx]) * 100, 1),
        "checks": checks,
    }

    # ---- 赛中进程：实时概率轨迹 + 进球事件摆动
    goals = [g for g in review.get("timeline", []) if g.get("type") == "goal"]
    goals.sort(key=lambda g: g["minute"] or 0)
    trajectory = []
    state = [0, 0]
    gi = 0
    for m in range(0, 91):
        while gi < len(goals) and (goals[gi]["minute"] or 0) <= m:
            g = goals[gi]
            if g.get("score"):
                state = list(g["score"])
            gi += 1
        p = live_win_probs(lh, la, state[0], state[1], m)
        trajectory.append({"m": m, "h": round(float(p[0]) * 100, 1), "d": round(float(p[1]) * 100, 1),
                           "a": round(float(p[2]) * 100, 1), "score": state[:]})
    events_out = []
    lead_m = tied_m = trail_m = 0
    for pt in trajectory[:90]:
        s = pt["score"]
        if s[0] > s[1]:
            lead_m += 1
        elif s[0] == s[1]:
            tied_m += 1
        else:
            trail_m += 1
    for g in goals:
        m = g["minute"] or 0
        s_after = g.get("score") or [0, 0]
        side = g.get("team")
        s_before = [s_after[0] - (1 if side == "home" else 0), s_after[1] - (1 if side == "away" else 0)]
        p_b = live_win_probs(lh, la, s_before[0], s_before[1], m)
        p_a = live_win_probs(lh, la, s_after[0], s_after[1], m)
        events_out.append({
            "minute": m, "label": g.get("label"), "team": side,
            "player": g.get("player"), "assist": g.get("assist"), "header": bool(g.get("header")),
            "score": s_after,
            "p_before": [round(float(x) * 100, 1) for x in p_b],
            "p_after": [round(float(x) * 100, 1) for x in p_a],
            "swing_home_pp": round(float(p_a[0] - p_b[0]) * 100, 1),
            "swing_draw_pp": round(float(p_a[1] - p_b[1]) * 100, 1),
            "swing_away_pp": round(float(p_a[2] - p_b[2]) * 100, 1),
        })
    ht_score = [0, 0]
    for g in goals:
        if (g["minute"] or 0) <= 45 and g.get("score"):
            ht_score = list(g["score"])
    p_ht = live_win_probs(lh, la, ht_score[0], ht_score[1], 45)
    avg_h = float(np.mean([p["h"] for p in trajectory[:90]]))
    in_match = {
        "trajectory": trajectory, "events": events_out,
        "half_score": ht_score, "halftime_probs": [round(float(x) * 100, 1) for x in p_ht],
        "avg_home_prob": round(avg_h, 1),
        "lead_minutes": lead_m, "tied_minutes": tied_m, "trail_minutes": trail_m,
        "never_trailed": trail_m == 0,
        "cards": review.get("cards", []),
    }

    # ---- 技术统计与影响程度
    st = review.get("team_stats", {})
    sh, sa = st.get("home", {}), st.get("away", {})
    stat_defs = [
        ("xg", "预期进球 xG", 2), ("shots", "射门", 0), ("sot", "射正", 0),
        ("possession", "控球率 %", 0), ("saves", "扑救", 0), ("corners", "角球", 0),
        ("blocked", "封堵射门", 0), ("pass_pct", "传球成功率 %", 1),
        ("fouls", "犯规", 0), ("yellow", "黄牌", 0),
    ]
    stat_rows = []
    for key, label, nd in stat_defs:
        hv, av = sh.get(key), sa.get(key)
        if hv is None or av is None:
            continue
        stat_rows.append({"key": key, "label": label, "home": round(float(hv), nd), "away": round(float(av), nd),
                          "higher": "home" if hv > av else ("away" if av > hv else "tie")})

    xg_h, xg_a = sh.get("xg"), sa.get("xg")
    xg_outcome = None
    if xg_h and xg_a:
        Mx = score_matrix(float(xg_h), float(xg_a))
        xg_p = np.array([float(np.tril(Mx, -1).sum()), float(np.trace(Mx)), float(np.triu(Mx, 1).sum())])
        xg_outcome = {"probs": [round(float(x) * 100, 1) for x in xg_p],
                      "home_goals_minus_xg": round(score[0] - xg_h, 2),
                      "away_goals_minus_xg": round(score[1] - xg_a, 2)}

    p_home_league = float((cur["result"] == "H").mean()) * 100
    impacts = []
    for ev in events_out:
        ev_name = f"{ev['label']} {'头球破门' if ev['header'] else '进球'} · {ev['player']}"
        team_zh = home if ev["team"] == "home" else away
        impacts.append({
            "factor": f"{ev_name}（{team_zh}）", "kind": "赛中事件",
            "impact_pp": ev["swing_home_pp"],
            "detail": f"比分 {ev['score'][0]}-{ev['score'][1]}，{home}实时胜率 {ev['p_before'][0]:.1f}% → {ev['p_after'][0]:.1f}%",
        })
    impacts.append({
        "factor": f"赛前实力溢价（{home} vs 联赛主场均值）", "kind": "赛前",
        "impact_pp": round(float(model_probs[0]) * 100 - p_home_league, 1),
        "detail": f"模型主胜 {model_probs[0]*100:.1f}% vs 联赛主场平均胜率 {p_home_league:.1f}%",
    })
    if xg_outcome:
        impacts.append({
            "factor": "实际 xG 表现（相对赛前预期）", "kind": "过程数据",
            "impact_pp": round(xg_outcome["probs"][0] - float(model_probs[0]) * 100, 1),
            "detail": f"按实际 xG {xg_h:.2f} : {xg_a:.2f} 折算主胜 {xg_outcome['probs'][0]:.1f}%，比赛前模型 {model_probs[0]*100:.1f}% "
                      f"{'低' if xg_outcome['probs'][0] < model_probs[0]*100 else '高'} "
                      f"{abs(xg_outcome['probs'][0] - model_probs[0]*100):.1f}pp",
        })
    impacts.sort(key=lambda x: -abs(x["impact_pp"]))

    # ---- 结论要点
    key_points = []
    if odds_out:
        h_close = odds_out["outcomes"][0]
        key_points.append(
            f"市场与模型同向：{odds_out['provider']} 收盘去水后给 {home} {h_close['close_devig']:.1f}%（模型 {h_close['model_prob']:.1f}%），"
            f"开盘 {h_close['open_devig']:.1f}% → 收盘 {h_close['close_devig']:.1f}%（{h_close['drift_pp']:+.1f}pp）。")
        tc, to = odds_out["total"]["close"], odds_out["total"]["open"]
        if tc.get("line") and to.get("line"):
            tg = score[0] + score[1]
            if tg > to["line"] and tg < tc["line"]:
                tot_note = f"实际 {tg} 球，落在两条线之间：按开盘 2.5 属大球命中，按收盘 3.5 属小球命中"
            else:
                tot_note = f"实际 {tg} 球"
            key_points.append(f"总进球盘口从 {to['line']} 球升至 {tc['line']} 球，市场预期进球上调；{tot_note}。")
    key_points.append(
        f"命中情况：模型预测 {labels[model_pred]}（{model_probs[model_idx]*100:.1f}%）、比分 {si}-{sj}，"
        f"实际 {score[0]}-{score[1]} {labels[result]}——胜负{'命中' if model_pred == result else '未中'}"
        f"{'，比分命中' if [si, sj] == score else '，比分未中'}。")
    if events_out:
        swings = "；".join(f"{e['label']} {e['player']}（{e['swing_home_pp']:+.1f}pp）" for e in events_out)
        key_points.append(f"赛中实时胜率摆动：{swings}；{home}领先 {lead_m} 分钟、平局 {tied_m} 分钟、落后 {trail_m} 分钟。")
    if xg_outcome:
        key_points.append(
            f"过程数据：xG {xg_h:.2f} : {xg_a:.2f}，折算主胜仅 {xg_outcome['probs'][0]:.1f}%——过程只是小优；"
            f"{home}把 {xg_h:.2f} xG 转化为 {score[0]} 球（{xg_outcome['home_goals_minus_xg']:+.2f}），"
            f"{away} {xg_a:.2f} xG 仅进 {score[1]} 球（{xg_outcome['away_goals_minus_xg']:+.2f}）。")

    coach_review = build_coach_review(review, goals, trajectory, home, away, score)

    return {
        "event_id": review.get("event_id"), "date": review["date"],
        "home": review["home"], "away": review["away"],
        "home_cn": home, "away_cn": away,
        "home_full": review.get("home_full"), "away_full": review.get("away_full"),
        "venue": review.get("venue"), "score": score,
        "model": {
            "probs": [round(float(x) * 100, 1) for x in model_probs],
            "components": {"elo": [round(float(x) * 100, 1) for x in match["elo"]],
                           "poisson": [round(float(x) * 100, 1) for x in match["poisson"]],
                           "ml": [round(float(x) * 100, 1) for x in match["ml"]]},
            "exp_goals": [round(float(lh), 2), round(float(la), 2)],
            "pred_result": model_pred, "pred_label": labels[model_pred],
            "pred_score": [si, sj],
        },
        "odds": odds_out,
        "hit": hit,
        "in_match": in_match,
        "team_stats": {"home": sh, "away": sa},
        "stat_rows": stat_rows,
        "xg_outcome": xg_outcome,
        "impacts": impacts,
        "key_points": key_points,
        "coach_review": coach_review,
    }


# ---------------------------------------------------------------- main pipeline
def run():
    now_utc = datetime.now(timezone.utc)
    matches = pd.read_csv(os.path.join(EPL_DIR, "epl_matches.csv"), parse_dates=["date"], dtype={"season": str})
    fixtures = json.load(open(os.path.join(EPL_DIR, "epl_fixtures.json")))
    players = json.load(open(os.path.join(EPL_DIR, "epl_players.json")))

    out, _, _ = compute_elo_features(matches)
    cur = out[out["season"] == CURRENT_SEASON].copy()
    cur_teams = sorted(set(cur["home"]) | set(cur["away"]))
    table = build_table(cur)
    table_rank = {r["team"]: r for r in table}

    # ---- 权重视角：在上一赛季 2526 上网格搜索 elo/poisson/ml 权重（ML 用 2122-2425 训练）
    log.info("训练集成模型（2122-2425）并搜索权重...")
    ml_tune = train_ml(out, ["2122", "2223", "2324", "2425"])
    s2526 = out[out["season"] == "2526"].copy()
    X2526 = s2526[FEATURE_COLS].values
    mlp2526 = ml_proba(ml_tune, X2526)
    elop2526 = np.array([elo_probs(e) for e in s2526["elo_diff"].values])
    pm_2526 = fit_poisson_model(out, pd.Timestamp("2026-08-01"))
    pois_rows = []
    sc2526 = []
    for _, r in s2526.iterrows():
        lh, la = poisson_lambdas(pm_2526, r["home"], r["away"])
        pp, _, _ = poisson_probs(lh, la)
        pois_rows.append(pp)
    pois2526 = np.array(pois_rows)
    y2526 = s2526["result"].map({"H": 0, "D": 1, "A": 2}).values
    best_w, best_ll = (0.25, 0.40, 0.35), 1e9
    for w_e in np.arange(0.0, 0.61, 0.05):
        for w_p in np.arange(0.0, 0.71 - w_e + 1e-9, 0.05):
            w_m = 1.0 - w_e - w_p
            if w_m < -1e-9:
                continue
            mix = w_e * elop2526 + w_p * pois2526 + w_m * mlp2526
            mix = np.clip(mix, 1e-6, 1)
            mix = mix / mix.sum(axis=1, keepdims=True)
            ll = -np.mean(np.log(mix[np.arange(len(y2526)), y2526]))
            if ll < best_ll:
                best_ll = ll
                best_w = (float(round(w_e, 2)), float(round(w_p, 2)), float(round(w_m, 2)))
    log.info(f"权重（2526 验证 logloss={best_ll:.4f}）: Elo={best_w[0]:.2f} 泊松={best_w[1]:.2f} ML={best_w[2]:.2f}")
    w_e, w_p, w_m = best_w

    # ---- 正式模型：ML 在 2122-2526 全量重训
    log.info("训练正式集成模型（2122-2526）...")
    ml = train_ml(out, TRAIN_SEASONS)

    # ---- 当前赛季逐周 walk-forward 泊松 + 回测
    log.info("当前赛季 walk-forward 回测...")
    cur_sorted = cur.sort_values("date").reset_index(drop=True)
    cur_dates = sorted(cur_sorted["date"].unique())
    poisson_cache = {}
    bt_rows = []
    # 按 ~10 天为一个块重拟合
    last_fit = None
    pm_now = None
    for di, dt in enumerate(cur_dates):
        dt_ts = pd.Timestamp(dt)
        if last_fit is None or (dt_ts - last_fit).days >= 7:
            pm_now = fit_poisson_model(out, dt_ts)
            last_fit = dt_ts
        block = cur_sorted[cur_sorted["date"] == dt_ts]
        idxs = block.index.values
        if len(idxs) == 0:
            continue
        Xb = block[FEATURE_COLS].values
        mlpb = ml_proba(ml, Xb)
        elopb = np.array([elo_probs(e) for e in block["elo_diff"].values])
        for k, (_, r) in enumerate(block.iterrows()):
            lh, la = poisson_lambdas(pm_now, r["home"], r["away"])
            pp, (si, sj), Msc = poisson_probs(lh, la)
            base = np.clip(w_e * elopb[k] + w_p * pp + w_m * mlpb[k], 0.02, 0.96)
            base = base / base.sum()
            pi_bt = int(np.argmax(base))
            nm = Msc.shape[0]
            ia, ib = np.meshgrid(np.arange(nm), np.arange(nm), indexing="ij")
            msk = (ia > ib) if pi_bt == 0 else ((ia == ib) if pi_bt == 1 else (ia < ib))
            si, sj = map(int, np.unravel_index(np.argmax(np.where(msk, Msc, 0.0)), Msc.shape))
            mk = devig_from_odds(r)
            bt_rows.append({
                "date": r["date"].strftime("%Y-%m-%d"), "home": r["home"], "away": r["away"],
                "home_cn": team_cn(r["home"]), "away_cn": team_cn(r["away"]),
                "hg": int(r["hg"]), "ag": int(r["ag"]), "result": r["result"],
                "probs": [round(float(x), 4) for x in base],
                "pred": ["H", "D", "A"][int(np.argmax(base))],
                "pred_score": [si, sj],
                "poisson": [round(float(x), 4) for x in pp],
                "elo": [round(float(x), 4) for x in elopb[k]],
                "ml": [round(float(x), 4) for x in mlpb[k]],
                "market": None if mk is None else [round(float(x), 4) for x in mk],
                "lh": round(lh, 2), "la": round(la, 2),
            })
    log.info(f"回测样本: {len(bt_rows)} 场")

    # ---- 回测指标
    y_true = np.array([[1 if r["result"] == "H" else 0, 1 if r["result"] == "D" else 0, 1 if r["result"] == "A" else 0] for r in bt_rows])
    pred_cls = np.array([["H", "D", "A"].index(r["pred"]) for r in bt_rows])
    true_cls = np.array([["H", "D", "A"].index(r["result"]) for r in bt_rows])
    probs_all = np.array([r["probs"] for r in bt_rows])
    n_bt = len(bt_rows)
    acc = float((pred_cls == true_cls).mean())
    logloss = float(-np.mean(np.log(np.clip(probs_all[np.arange(n_bt), true_cls], 1e-6, 1))))
    brier = float(np.mean(np.sum((probs_all - y_true) ** 2, axis=1)))
    conf = np.zeros((3, 3), dtype=int)
    for t, p in zip(true_cls, pred_cls):
        conf[t, p] += 1
    # 市场基准（有赔率的场次）
    mk_rows = [r for r in bt_rows if r["market"] is not None]
    if mk_rows:
        mk_p = np.array([r["market"] for r in mk_rows])
        mk_pred = mk_p.argmax(axis=1)
        mk_true = np.array([["H", "D", "A"].index(r["result"]) for r in mk_rows])
        mk_acc = float((mk_pred == mk_true).mean())
        mk_ll = float(-np.mean(np.log(np.clip(mk_p[np.arange(len(mk_rows)), mk_true], 1e-6, 1))))
    else:
        mk_acc, mk_ll = None, None
    # 置信度分桶
    conf_max = probs_all.max(axis=1)
    pred_ok = (pred_cls == true_cls)
    buckets = []
    for lo, hi in [(0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]:
        mask = (conf_max >= lo) & (conf_max < hi)
        if mask.sum() > 0:
            buckets.append({"bucket": f"{int(lo*100)}-{int(min(hi,1)*100)}%", "n": int(mask.sum()),
                            "acc": round(float(pred_ok[mask].mean()), 3),
                            "avg_conf": round(float(conf_max[mask].mean()), 3)})
    # 概率校准（按预测结果类别）
    calibration = []
    for lo in np.arange(0.0, 1.0, 0.1):
        hi = lo + 0.1
        mask = (probs_all >= lo) & (probs_all < hi)
        if mask.sum() >= 5:
            calibration.append({"bin": f"{int(lo*100)}-{int(hi*100)}", "n": int(mask.sum()),
                                "pred_mean": round(float(probs_all[mask].mean()), 3),
                                "actual": round(float(y_true[mask].mean()), 3)})
    # 各模型单独准确率
    def _acc_of(key):
        arr = np.array([r[key] for r in bt_rows])
        return round(float((arr.argmax(axis=1) == true_cls).mean()), 4)
    # 历史完赛赔率校验
    recent_bt = bt_rows[-24:]

    # ---- 智能体评估 & 权重
    weights_doc = load_agent_weights()
    roster = []
    for name, desc, color in AGENT_META:
        ok = 0
        cnt = 0
        for r in bt_rows:
            base = np.array(r["probs"]); mlp = np.array(r["ml"]); pois = np.array(r["poisson"]); elop = np.array(r["elo"])
            mk = None if r["market"] is None else np.array(r["market"])
            pick, _, _ = agent_decision(name, base, mlp, pois, elop, mk)
            ok += int(pick == r["result"])
            cnt += 1
        acc_a = ok / max(cnt, 1)
        roster.append({"name": name, "desc": desc, "color": color, "accuracy": round(acc_a, 4),
                       "correct": ok, "n": cnt, "last_acc": round(acc_a, 4)})
    roster.sort(key=lambda x: -x["accuracy"])
    raw = {r["name"]: max(r["accuracy"] - 0.30, 0.02) for r in roster}
    s = sum(raw.values())
    weights = {k: round(v / s, 4) for k, v in raw.items()}
    weights_doc["round"] = weights_doc.get("round", 0) + 1
    weights_doc["weights"] = weights
    weights_doc["history"] = (weights_doc.get("history", []) + [{
        "round": weights_doc["round"], "ts": now_utc.strftime("%Y-%m-%d %H:%M"),
        "accuracy": {r["name"]: r["accuracy"] for r in roster}}])[-20:]
    save_agent_weights(weights_doc)
    for r in roster:
        r["weight"] = weights.get(r["name"], 0)

    # ---- 当前未开赛预测
    log.info("预测未开赛比赛...")
    pm_final = fit_poisson_model(out, pd.Timestamp(now_utc.replace(tzinfo=None)) + pd.Timedelta(days=1))
    live_feats, elo_now = build_live_features(out, fixtures)
    mlp_live = ml_proba(ml, live_feats[FEATURE_COLS].values)
    elop_live = np.array([elo_probs(e) for e in live_feats["elo_diff"].values])
    # 球队进攻/防守强度（用于展示 & 球员模拟）
    exp_atk = {t: math.exp(pm_final["coef_attack"][pm_final["tix"][t]]) for t in cur_teams if t in pm_final["tix"]}
    exp_def = {t: math.exp(pm_final["coef_defense"][pm_final["tix"][t]]) for t in cur_teams if t in pm_final["tix"]}
    mean_atk = float(np.mean(list(exp_atk.values())))
    mean_def = float(np.mean(list(exp_def.values())))
    for tb in table:
        t = tb["team"]
        tb["elo"] = round(float(elo_now.get(t, 1500.0)), 1)
        tb["attack"] = round(exp_atk.get(t, mean_atk) / mean_atk, 3)
        tb["defense"] = round(mean_def / exp_def.get(t, mean_def), 3)  # >1 防守更强

    fixtures_out = []
    for k, f in enumerate(fixtures):
        lh, la = poisson_lambdas(pm_final, f["home"], f["away"])
        pp, (si, sj), M = poisson_probs(lh, la)
        elop = elop_live[k]
        mlp = mlp_live[k]
        base = np.clip(w_e * elop + w_p * pp + w_m * mlp, 0.02, 0.96)
        base = base / base.sum()
        pi = int(np.argmax(base))
        consistent = np.zeros_like(M, dtype=bool)
        for a_ in range(M.shape[0]):
            for b_ in range(M.shape[1]):
                if (pi == 0 and a_ > b_) or (pi == 1 and a_ == b_) or (pi == 2 and a_ < b_):
                    consistent[a_, b_] = True
        Mc = np.where(consistent, M, 0.0)
        si, sj = map(int, np.unravel_index(np.argmax(Mc), Mc.shape))
        mk = np.array([f["implied"]["H"], f["implied"]["D"], f["implied"]["A"]])
        edge = base - mk
        labels = ["H", "D", "A"]
        vi = int(np.argmax(edge))
        evs = [base[i] * f["best_odds"][labels[i]] - 1 for i in range(3)]
        value = {
            "pick": labels[vi], "pick_zh": {"H": "主胜", "D": "平局", "A": "客胜"}[labels[vi]],
            "edge": round(float(edge[vi]), 4), "ev": round(float(max(evs)), 3),
            "ev_pick": labels[int(np.argmax(evs))],
            "has_value": bool(edge[vi] >= 0.04),
        }
        # 智能体
        agents_out = []
        cons = np.zeros(3)
        votes = {"H": 0, "D": 0, "A": 0}
        for name, _, color in AGENT_META:
            pick, pconf, ap = agent_decision(name, base, mlp, pp, elop, mk)
            wt = weights.get(name, 1 / 6)
            cons += wt * ap
            votes[pick] += 1
            agents_out.append({"name": name, "color": color, "pick": pick,
                               "pick_zh": {"H": "主胜", "D": "平局", "A": "客胜"}[pick],
                               "conf": round(pconf, 3), "weight": round(wt, 3),
                               "probs": [round(float(x), 3) for x in ap]})
        cons = cons / cons.sum()
        cons_pick = labels[int(np.argmax(cons))]
        # 关键因素
        r_h = table_rank.get(f["home"], {}); r_a = table_rank.get(f["away"], {})
        h_cn, a_cn = team_cn(f["home"]), team_cn(f["away"])
        factors = []
        ed = float(live_feats.loc[k, "elo_diff"])
        stronger = h_cn if ed > 0 else a_cn
        factors.append(f"Elo 差值 {ed:+.0f}（{stronger}占优）")
        factors.append(f"近5场状态 {h_cn} {live_feats.loc[k,'form_h']:.2f} 分/场 vs {a_cn} {live_feats.loc[k,'form_a']:.2f} 分/场")
        if r_h.get("xg_pg") and r_a.get("xg_pg"):
            factors.append(f"场均 xG {h_cn} {r_h['xg_pg']:.2f} vs {a_cn} {r_a['xg_pg']:.2f}；场均 xGA {r_h['xga_pg']:.2f} vs {r_a['xga_pg']:.2f}")
        factors.append(f"积分榜 第{r_h.get('rank','?')} {h_cn}（{r_h.get('pts','?')}分） vs 第{r_a.get('rank','?')} {a_cn}（{r_a.get('pts','?')}分）")
        factors.append(f"市场隐含：主胜 {mk[0]*100:.0f}% / 平 {mk[1]*100:.0f}% / 客胜 {mk[2]*100:.0f}%（{f['books']} 家公司）")
        _flat = np.argsort(Mc.ravel())[::-1][:5]
        top_scores_out = []
        for _fi in _flat:
            _a, _b = np.unravel_index(_fi, M.shape)
            top_scores_out.append({"score": f"{int(_a)}-{int(_b)}", "p": round(float(M[_a, _b]), 4)})
        kick = pd.to_datetime(f["commence_time"]).tz_convert("Asia/Shanghai")
        fixtures_out.append({
            **f,
            "kickoff_cst": kick.strftime("%m-%d %H:%M"),
            "kickoff_date": kick.strftime("%Y-%m-%d"),
            "home_cn": team_cn(f["home"]), "away_cn": team_cn(f["away"]),
            "home_full": team_full(f["home"]), "away_full": team_full(f["away"]),
            "home_rank": r_h.get("rank"), "away_rank": r_a.get("rank"),
            "home_pts": r_h.get("pts"), "away_pts": r_a.get("pts"),
            "probs": {"H": round(float(base[0]), 4), "D": round(float(base[1]), 4), "A": round(float(base[2]), 4)},
            "components": {"elo": [round(float(x), 4) for x in elop], "poisson": [round(float(x), 4) for x in pp],
                           "ml": [round(float(x), 4) for x in mlp]},
            "exp_goals": {"home": round(lh, 2), "away": round(la, 2)},
            "pred_result": labels[int(np.argmax(base))],
            "pred_label": {"H": "主胜", "D": "平局", "A": "客胜"}[labels[int(np.argmax(base))]],
            "pred_score": [si, sj],
            "score_probs": {"home_win": round(float(base[0]), 3), "draw": round(float(base[1]), 3),
                            "away_win": round(float(base[2]), 3),
                            "top_scores": top_scores_out},
            "confidence": round(float(base.max()), 4),
            "fair_odds": {"H": fmt_odds(float(base[0])), "D": fmt_odds(float(base[1])), "A": fmt_odds(float(base[2]))},
            "market": {"avg_odds": f["avg_odds"], "best_odds": f["best_odds"], "implied": f["implied"]},
            "edge": {"H": round(float(edge[0]), 4), "D": round(float(edge[1]), 4), "A": round(float(edge[2]), 4)},
            "value": value,
            "agents": agents_out,
            "consensus": {"pick": cons_pick, "pick_zh": {"H": "主胜", "D": "平局", "A": "客胜"}[cons_pick],
                          "probs": {"H": round(float(cons[0]), 3), "D": round(float(cons[1]), 3), "A": round(float(cons[2]), 3)},
                          "votes": votes},
            "factors": factors,
        })

    # 分轮次
    rounds = defaultdict(list)
    for fx in fixtures_out:
        d0 = datetime.strptime(fx["kickoff_date"], "%Y-%m-%d")
        rounds[fx["kickoff_date"]].append(fx)
    rounds_list = []
    for d in sorted(rounds.keys()):
        # 按 12/20-21、12/26-27 这种自然聚类分组命名
        rounds_list.append({"date": d, "matches": rounds[d]})
    # 合并相近的日期为轮次：日期差 <= 3 天视为同一轮
    rmerged = []
    for rd in rounds_list:
        dd = datetime.strptime(rd["date"], "%Y-%m-%d")
        if rmerged and (dd - datetime.strptime(rmerged[-1]["end"], "%Y-%m-%d")).days <= 3:
            rmerged[-1]["matches"].extend(rd["matches"])
            rmerged[-1]["end"] = rd["date"]
        else:
            rmerged.append({"start": rd["date"], "end": rd["date"], "matches": list(rd["matches"])})
    for i, rm in enumerate(rmerged):
        rm["name"] = f"第 {i+1} 波 · {rm['start'][5:]} 至 {rm['end'][5:]}"
        rm["matches"].sort(key=lambda x: x["commence_time"])
    log.info(f"预测 {len(fixtures_out)} 场，分 {len(rmerged)} 个比赛时段")

    # ---- 剩余赛程（双循环补全）并模拟冠军/前四/降级
    log.info("蒙特卡洛模拟赛季剩余赛程...")
    played_pairs = set(zip(cur["home"], cur["away"]))
    all_pairs = [(h, a) for h in cur_teams for a in cur_teams if h != a]
    remaining_pairs = [p for p in all_pairs if p not in played_pairs]
    log.info(f"剩余赛程: {len(remaining_pairs)} 场（已赛 {len(played_pairs)}）")
    rng = np.random.default_rng(RNG_SEED)
    nrem = len(remaining_pairs)
    lam_h = np.zeros(nrem); lam_a = np.zeros(nrem)
    for i, (h, a) in enumerate(remaining_pairs):
        lam_h[i], lam_a[i] = poisson_lambdas(pm_final, h, a)
    gh = rng.poisson(lam_h[:, None], size=(nrem, SIM_N))
    ga = rng.poisson(lam_a[:, None], size=(nrem, SIM_N))
    team_idx = {t: i for i, t in enumerate(cur_teams)}
    pts_add = np.zeros((len(cur_teams), SIM_N))
    gd_add = np.zeros((len(cur_teams), SIM_N))
    gf_add = np.zeros((len(cur_teams), SIM_N))
    for i, (h, a) in enumerate(remaining_pairs):
        ih, ia = team_idx[h], team_idx[a]
        hh = gh[i]; aa = ga[i]
        pts_add[ih] += np.where(hh > aa, 3, np.where(hh == aa, 1, 0))
        pts_add[ia] += np.where(aa > hh, 3, np.where(hh == aa, 1, 0))
        gd_add[ih] += hh - aa
        gd_add[ia] += aa - hh
        gf_add[ih] += hh
        gf_add[ia] += aa
    base_pts = np.array([table_rank[t]["pts"] for t in cur_teams], dtype=float)
    base_gd = np.array([table_rank[t]["gd"] for t in cur_teams], dtype=float)
    final_pts = base_pts[:, None] + pts_add
    final_gd = base_gd[:, None] + gd_add
    # rank 用 (pts, gd, gf) 排序
    order = np.lexsort((gf_add, final_gd, final_pts), axis=0)[::-1, :]  # 降序：第 0 行为冠军
    rank_pos = np.zeros_like(order)
    rows_idx = np.arange(len(cur_teams))[:, None]
    rank_pos[order, np.arange(SIM_N)[None, :]] = np.arange(len(cur_teams))[:, None] + 1
    title_sim = []
    for i, t in enumerate(cur_teams):
        p_title = float((rank_pos[i] == 1).mean())
        p_top4 = float((rank_pos[i] <= 4).mean())
        p_top5 = float((rank_pos[i] <= 5).mean())
        p_releg = float((rank_pos[i] >= 18).mean())
        title_sim.append({
            "team": t, "cn": team_cn(t), "full": team_full(t),
            "rank": table_rank[t]["rank"], "pts": table_rank[t]["pts"],
            "exp_points": round(float(final_pts[i].mean()), 1),
            "exp_rank": round(float(rank_pos[i].mean()), 1),
            "p_title": round(p_title, 4), "fair_title": fmt_odds(p_title) if p_title > 0.0005 else None,
            "p_top4": round(p_top4, 4), "fair_top4": fmt_odds(p_top4) if p_top4 > 0.0005 else None,
            "p_top5": round(p_top5, 4),
            "p_releg": round(p_releg, 4), "fair_releg": fmt_odds(p_releg) if p_releg > 0.0005 else None,
        })
    title_sim.sort(key=lambda x: -x["p_title"])

    # ---- 金靴 / 助攻王 模拟
    log.info("模拟金靴 / 助攻王...")
    rem_matches_by_team = {t: 38 - table_rank[t]["played"] for t in cur_teams}

    def player_sim(cands, stat_key, n_top=16, prior_matches=4.0, prior_rate=0.18, team_power=0.35, sigma=0.22):
        cands = sorted(cands, key=lambda p: (-p[stat_key], -p["goals"] if stat_key == "assists" else -p["assists"]))[:25]
        cur_vals = np.array([p[stat_key] for p in cands], dtype=float)
        rates = []
        rems = []
        for p in cands:
            n = max(p["matches"], 1)
            rate = (p[stat_key] + prior_matches * prior_rate) / (n + prior_matches)
            atk = exp_atk.get(p["team"], mean_atk) / mean_atk
            rate = rate * (atk ** team_power)
            rem = rem_matches_by_team.get(p["team"], 22)
            rates.append(rate)
            rems.append(rem)
        lambdas = np.array(rates) * np.array(rems)
        noise = np.exp(rng.normal(0, sigma, size=(len(cands), SIM_N)))
        add = rng.poisson(lambdas[:, None] * noise)
        totals = add + cur_vals[:, None]
        mx = totals.max(axis=0)
        wins = (totals == mx[None, :])
        share = wins / wins.sum(axis=0, keepdims=True)
        probs = share.mean(axis=1)
        res = []
        for i, p in enumerate(cands):
            res.append({
                "name": p["name"], "team": p["team"], "team_cn": team_cn(p["team"]),
                "pos": p["pos"], "age": p.get("age"), "matches": p["matches"],
                "goals": p["goals"], "assists": p["assists"],
                "shots": p.get("shots", 0), "sot": p.get("sot", 0),
                "proj_total": round(float(cur_vals[i] + lambdas[i]), 1),
                "rate_pg": round(float(rates[i] * (exp_atk.get(p["team"], mean_atk) / mean_atk) ** 0), 3),
                "p_win": round(float(probs[i]), 4),
                "fair_odds": fmt_odds(float(probs[i])) if probs[i] > 0.0005 else None,
            })
        res.sort(key=lambda x: -x["p_win"])
        return res[:n_top]

    golden_boot = player_sim(players, "goals", n_top=15)
    assist_king = player_sim(players, "assists", n_top=12)

    # ---- 图表数据
    top_prog = [r["team"] for r in table[:8]]
    prog = points_progression(cur, top_prog)
    progression = {
        "max_gw": max(len(v) - 1 for v in prog.values()),
        "series": [{"team": t, "cn": team_cn(t), "pts": prog[t]} for t in top_prog],
    }
    max_len = max(len(v) for v in prog.values())
    for s in progression["series"]:
        if len(s["pts"]) < max_len:
            s["pts"] = s["pts"] + [None] * (max_len - len(s["pts"]))
    # 进球走势（各轮/按日期）：按赛季周统计总进球
    cur2 = cur.copy()
    cur2["week"] = cur2["date"].dt.to_period("W").dt.start_time
    gw_goals = cur2.groupby("week").agg(goals=("hg", "sum")).reset_index()
    goals_by_week = [{"date": d.strftime("%m-%d"), "goals": int(g)} for d, g in zip(gw_goals["week"], gw_goals["goals"])]

    # 球队攻防散点
    scatter = [{"team": r["team"], "cn": r["cn"], "xg_pg": r["xg_pg"], "xga_pg": r["xga_pg"], "pts": r["pts"],
                "rank": r["rank"]} for r in table if r["xg_pg"] is not None]

    # 近 24 场回测明细
    recent = []
    for r in recent_bt:
        recent.append({
            "date": r["date"], "home_cn": r["home_cn"], "away_cn": r["away_cn"],
            "home": r["home"], "away": r["away"], "score": f"{r['hg']}-{r['ag']}",
            "pred": r["pred_score"], "probs": r["probs"], "pred_result": r["pred"],
            "result": r["result"], "correct": bool(r["pred"] == r["result"]),
            "market": r["market"],
        })

    # ---- 重点比赛复盘
    review_raw = None
    review_path = os.path.join(EPL_DIR, "epl_review.json")
    if os.path.exists(review_path):
        try:
            review_raw = json.load(open(review_path))
        except Exception as ex:
            log.warning(f"读取重点复盘数据失败: {ex}")
    featured = build_featured_review(review_raw, bt_rows, cur)
    if featured:
        log.info(f"重点复盘: {featured['home_cn']} {featured['score'][0]}-{featured['score'][1]} {featured['away_cn']} · "
                 f"模型{featured['hit']['model_pred_zh']} {'命中' if featured['hit']['model_hit'] else '未中'}")
    else:
        log.warning("重点复盘未生成")

    # ---- 汇总输出
    next_kick = min(f["commence_time"] for f in fixtures) if fixtures else None
    next_kick_cst = pd.to_datetime(next_kick).tz_convert("Asia/Shanghai").strftime("%m-%d %H:%M") if next_kick else None
    generated_local = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gen_cst = (now_utc + pd.Timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
    output = {
        "meta": {
            "title": "英超 2026-27 预测系统",
            "season": "2026-27",
            "generated_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_cst": gen_cst,
            "data_sources": ["football-data.co.uk", "ESPN", "The Odds API"],
            "weights": {"elo": w_e, "poisson": w_p, "ml": w_m},
            "validation_logloss": round(best_ll, 4),
            "sim_n": SIM_N,
        },
        "overview": {
            "matches_played": int(len(cur)),
            "matches_total": 380,
            "remaining": int(len(remaining_pairs)),
            "teams": len(cur_teams),
            "upcoming": len(fixtures_out),
            "next_kickoff_cst": next_kick_cst,
            "accuracy": round(acc, 4),
            "baseline_market_accuracy": None if mk_acc is None else round(mk_acc, 4),
            "logloss": round(logloss, 4),
            "brier": round(brier, 4),
            "table_leader": {"team": table[0]["team"], "cn": table[0]["cn"], "pts": table[0]["pts"]},
            "top_scorer": {"name": golden_boot[0]["name"], "team": golden_boot[0]["team_cn"], "goals": golden_boot[0]["goals"]},
        },
        "rounds": rmerged,
        "table": table,
        "title_sim": title_sim,
        "players": {"golden_boot": golden_boot, "assists": assist_king},
        "charts": {"progression": progression, "scatter": scatter, "goals_by_week": goals_by_week},
        "backtest": {
            "n": n_bt, "accuracy": round(acc, 4), "logloss": round(logloss, 4), "brier": round(brier, 4),
            "market_accuracy": None if mk_acc is None else round(mk_acc, 4),
            "market_logloss": None if mk_ll is None else round(mk_ll, 4),
            "market_n": len(mk_rows),
            "confusion": conf.tolist(),
            "buckets": buckets, "calibration": calibration,
            "model_accuracy": {"elo": _acc_of("elo"), "poisson": _acc_of("poisson"), "ml": _acc_of("ml"),
                               "ensemble": round(acc, 4)},
            "recent": recent,
        },
        "agents": {"roster": roster, "weights": weights},
        "featured_review": featured,
    }
    out_path = os.path.join(EPL_DIR, "epl_model_output.json")
    json.dump(output, open(out_path, "w"), ensure_ascii=False, indent=1)
    log.info(f"输出已保存: {out_path}")
    log.info(f"回测: 准确率 {acc*100:.1f}% (市场基准 {mk_acc*100 if mk_acc else 0:.1f}%), logloss {logloss:.3f}, Brier {brier:.3f}")
    log.info("冠军概率 Top5: " + ", ".join(f"{t['cn']} {t['p_title']*100:.1f}%" for t in title_sim[:5]))
    log.info("金靴 Top3: " + ", ".join(f"{p['name']} {p['p_win']*100:.1f}%" for p in golden_boot[:3]))
    log.info("助攻王 Top3: " + ", ".join(f"{p['name']} {p['p_win']*100:.1f}%" for p in assist_king[:3]))
    return output


if __name__ == "__main__":
    run()
