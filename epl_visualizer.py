"""
epl_visualizer.py - 英超 2026-27 预测仪表盘（白色主题 · 单文件静态页）
读取 data/epl/epl_model_output.json，生成 output/index.html
"""
import os, json, logging
from datetime import datetime, timezone

from epl_data import EPL_DIR

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>英超 2026-27 预测系统 · 数据实验室</title>
<meta name="description" content="英超 2026-27 赛季预测：逐场胜平负概率、比分预测、赔率价值分析、积分榜与球队数据可视化、夺冠/前四/降级赔率、金靴与助攻王赔率、模型回测。">
<meta name="theme-color" content="#ffffff">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='10' fill='%2337003c'/%3E%3Ctext x='32' y='43' font-family='Helvetica,Arial,sans-serif' font-size='26' font-weight='700' text-anchor='middle' fill='%23ffffff'%3EPL%3C/text%3E%3C/svg%3E">
<style>
:root{
  --bg:#ffffff; --ink:#101418; --ink2:#3d4752; --muted:#74808c; --line:#e6e9ed; --line2:#cfd5dc;
  --brand:#37003c; --brand-soft:#f4eef5; --green:#0e9f6e; --green-soft:#e8f7f1;
  --amber:#b45309; --amber-soft:#fdf3e2; --red:#c0392b; --red-soft:#fbeceb;
  --sans:"Avenir Next","Helvetica Neue","PingFang SC","Hiragino Sans GB","Microsoft YaHei",Arial,sans-serif;
  --mono:"SF Mono","JetBrains Mono","Menlo","Consolas",ui-monospace,monospace;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.6;-webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
button{font-family:inherit}
.wrap{max-width:1240px;margin:0 auto;padding:0 28px}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.muted{color:var(--muted)}
.small{font-size:12px}

/* top bar */
.topbar{position:sticky;top:0;z-index:50;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.tb-inner{max-width:1240px;margin:0 auto;padding:0 28px;height:60px;display:flex;align-items:center;gap:28px}
.logo{display:flex;align-items:center;gap:10px;flex-shrink:0}
.logo-mark{display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:6px;background:var(--brand);color:#fff;font-weight:700;font-size:13px;letter-spacing:.02em;font-family:var(--mono)}
.logo-text{display:flex;flex-direction:column;line-height:1.2}
.logo-text b{font-size:14px;font-weight:700;letter-spacing:.02em}
.logo-text small{font-size:10px;color:var(--muted);letter-spacing:.04em}
.nav{display:flex;gap:2px;flex:1;overflow-x:auto;scrollbar-width:none}
.nav::-webkit-scrollbar{display:none}
.nav a{padding:7px 12px;border-radius:4px;font-size:13px;color:var(--ink2);white-space:nowrap}
.nav a:hover{background:var(--brand-soft);color:var(--brand)}
.tb-meta{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--muted);white-space:nowrap;flex-shrink:0}
.live-dot{width:6px;height:6px;border-radius:50%;background:var(--green);display:inline-block}

/* hero */
.hero{padding:56px 0 40px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#faf8fb 0%,#ffffff 70%)}
.hero-grid{display:grid;grid-template-columns:1.5fr 1fr;gap:48px;align-items:end}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.14em;color:var(--brand);margin-bottom:14px;text-transform:uppercase}
.hero h1{font-size:46px;line-height:1.08;margin:0 0 18px;letter-spacing:-.01em;font-weight:700}
.hero h1 em{font-style:normal;color:var(--brand);font-family:var(--mono);font-weight:600;letter-spacing:-.02em}
.lede{color:var(--ink2);font-size:15px;max-width:56ch;margin:0 0 26px}
.hero-stats{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line2);border-bottom:1px solid var(--line)}
.hstat{padding:14px 14px 14px 0}
.hstat small{display:block;font-size:11px;color:var(--muted);letter-spacing:.05em;margin-bottom:3px}
.hstat b{font-family:var(--mono);font-size:22px;font-weight:600}
.hstat span{font-size:11px;color:var(--muted)}
.hero-right{border:1px solid var(--line);border-radius:6px;padding:20px 20px 16px;background:#fff}
.hr-title{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:14px}
.hr-title b{font-size:13px;letter-spacing:.05em}
.hr-title small{font-family:var(--mono);font-size:10px;color:var(--muted)}
.mini-row{display:grid;grid-template-columns:18px 1fr auto;gap:10px;align-items:center;padding:6px 0;font-size:13px}
.mini-row .rk{font-family:var(--mono);font-size:11px;color:var(--muted)}
.mini-row .nm b{font-weight:600}
.mini-row .nm small{color:var(--muted);font-size:11px;margin-left:5px}
.track{height:6px;background:#f0f1f4;border-radius:3px;overflow:hidden}
.track i{display:block;height:100%;border-radius:3px;background:var(--brand)}
.mini-row .pct{font-family:var(--mono);font-size:12px;min-width:44px;text-align:right}

/* sections */
.sec{padding:54px 0 10px}
.sec + .sec{border-top:1px solid var(--line)}
.sec-head{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin-bottom:26px}
.kicker{font-family:var(--mono);font-size:11px;letter-spacing:.14em;color:var(--brand);margin-bottom:8px}
.sec-head h2{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
.sec-head p{margin:0;color:var(--muted);max-width:66ch;font-size:13px}
.sec-note{font-family:var(--mono);font-size:11px;color:var(--muted);text-align:right;white-space:nowrap}
.panel{border:1px solid var(--line);border-radius:6px;background:#fff;padding:18px 20px}
.panel-h{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:12px}
.panel-h b{font-size:13px;letter-spacing:.03em}
.panel-h small{font-size:11px;color:var(--muted)}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid-2-asym{display:grid;grid-template-columns:1.15fr .85fr;gap:18px}

/* value strip */
.value-strip{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:18px}
.vchip{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);border-left:3px solid var(--green);border-radius:4px;padding:6px 10px;font-size:12px;background:#fff}
.vchip b{font-weight:600}
.vchip .edge{font-family:var(--mono);color:var(--green);font-weight:600}
.vlabel{font-size:11px;letter-spacing:.08em;color:var(--muted);margin:2px 0 8px;font-family:var(--mono)}

/* tabs */
.tabs{display:flex;gap:8px;margin-bottom:18px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:#fff;color:var(--ink2);border-radius:4px;padding:7px 14px;font-size:12px;cursor:pointer;transition:.15s}
.tab:hover{border-color:var(--line2)}
.tab.on{background:var(--brand);border-color:var(--brand);color:#fff;font-weight:600}
.round-panel{display:none}
.round-panel.on{display:block}
.matches-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}

/* match card */
.match{border:1px solid var(--line);border-radius:6px;padding:16px 18px 14px;background:#fff}
.m-top{display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--muted);font-family:var(--mono);margin-bottom:12px}
.m-top .m-tag{font-family:var(--sans);background:#f5f3f7;color:var(--brand);padding:2px 8px;border-radius:3px;font-size:11px;letter-spacing:.02em}
.m-teams{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;margin-bottom:14px}
.team{display:flex;flex-direction:column;min-width:0}
.team.h{text-align:left}
.team.a{text-align:right;align-items:flex-end}
.team b{font-size:17px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.team small{font-size:11px;color:var(--muted);font-family:var(--mono)}
.m-vs{text-align:center;min-width:74px}
.pred-pill{display:inline-block;font-size:12px;font-weight:600;padding:2px 10px;border-radius:3px;background:var(--brand-soft);color:var(--brand);white-space:nowrap}
.pred-pill.d{background:#f1f3f5;color:#475569}
.pred-pill.a{background:var(--green-soft);color:#076c4a}
.score{display:block;font-family:var(--mono);font-size:20px;font-weight:600;margin-top:4px;letter-spacing:.02em}
.prob-bar{display:flex;height:8px;border-radius:4px;overflow:hidden;background:#f0f1f4;gap:2px}
.prob-bar i{display:block;height:100%}
.prob-bar .h{background:var(--brand)}
.prob-bar .d{background:#9aa5b1}
.prob-bar .a{background:var(--green)}
.prob-nums{display:flex;justify-content:space-between;font-size:11px;color:var(--ink2);margin-top:5px;font-family:var(--mono)}
.odds-row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0 10px}
.ocell{border:1px solid var(--line);border-radius:4px;padding:7px 9px;font-size:11px;position:relative}
.ocell .ol{color:var(--muted);letter-spacing:.04em;margin-bottom:2px}
.ocell .ov{font-family:var(--mono);font-size:13px;font-weight:600}
.ocell .om{font-size:10px;color:var(--muted);font-family:var(--mono);margin-top:1px}
.ocell.val{border-color:var(--green);background:var(--green-soft)}
.ocell .vbadge{position:absolute;top:-7px;right:6px;background:var(--green);color:#fff;font-size:9px;padding:1px 5px;border-radius:2px;font-family:var(--mono);font-weight:600}
.cons-line{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:11px;color:var(--ink2);padding-top:10px;border-top:1px dashed var(--line);margin-bottom:4px}
.agent-dot{display:inline-flex;align-items:center;gap:3px;padding:1px 6px;border-radius:3px;background:#f6f7f9;font-size:10px;font-family:var(--mono);color:var(--ink2)}
.agent-dot i{width:5px;height:5px;border-radius:50%;display:inline-block}
.agent-dot.h{box-shadow:inset 0 -2px 0 var(--brand)}
.agent-dot.d{box-shadow:inset 0 -2px 0 #64748b}
.agent-dot.a{box-shadow:inset 0 -2px 0 var(--green)}
.match details{margin-top:8px}
.match summary{cursor:pointer;font-size:12px;color:var(--brand);list-style:none;display:inline-flex;align-items:center;gap:5px;padding:4px 0;user-select:none}
.match summary::-webkit-details-marker{display:none}
.match summary:after{content:"+";font-family:var(--mono)}
.match details[open] summary:after{content:"−"}
.detail-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px;padding-top:12px;border-top:1px solid var(--line)}
.d-block h5{margin:0 0 8px;font-size:11px;letter-spacing:.06em;color:var(--muted);font-weight:600;text-transform:uppercase}
.comp-row{display:grid;grid-template-columns:54px 1fr 52px;gap:8px;align-items:center;font-size:11px;margin-bottom:5px}
.comp-row .v{font-family:var(--mono);color:var(--ink2);text-align:right}
.agent-tbl{width:100%;border-collapse:collapse;font-size:11px}
.agent-tbl td{padding:4px 0;border-bottom:1px solid #f1f2f4}
.agent-tbl tr:last-child td{border-bottom:none}
.agent-tbl .aname{display:inline-flex;align-items:center;gap:5px}
.agent-tbl .dot{width:6px;height:6px;border-radius:50%;display:inline-block}
.agent-tbl .pick{font-family:var(--mono);font-weight:600}
.agent-tbl .pconf{font-family:var(--mono);color:var(--muted);text-align:right}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-family:var(--mono);font-size:11px;border:1px solid var(--line);border-radius:3px;padding:2px 7px;color:var(--ink2)}
.chip b{color:var(--brand)}
.factors{margin:0;padding-left:16px;font-size:12px;color:var(--ink2)}
.factors li{margin-bottom:4px}
.drift{font-size:11px;font-family:var(--mono);color:var(--muted);margin-top:8px}

/* tables */
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
table.data{width:100%;border-collapse:collapse;font-size:13px}
table.data th{font-size:11px;font-weight:600;color:var(--muted);letter-spacing:.03em;text-align:right;padding:10px 10px;border-bottom:1px solid var(--line2);white-space:nowrap;background:#fafbfc;position:sticky;top:0}
table.data th:first-child,table.data td:first-child{padding-left:16px}
table.data th:nth-child(2),table.data td:nth-child(2){text-align:left}
table.data td{padding:9px 10px;border-bottom:1px solid #f0f2f4;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
table.data tr:last-child td{border-bottom:none}
table.data tb{font-family:var(--mono)}
table.data td.team-cell{text-align:left}
table.data td.team-cell b{font-weight:600}
table.data td.team-cell small{display:block;font-size:10px;color:var(--muted);line-height:1.25}
tr.zone-ucl td:first-child{box-shadow:inset 3px 0 0 var(--brand)}
tr.zone-releg td:first-child{box-shadow:inset 3px 0 0 var(--red)}
tr.zone-releg td.team-cell b{color:var(--red)}
.rk{display:inline-flex;width:22px;height:22px;align-items:center;justify-content:center;font-family:var(--mono);font-size:11px;color:var(--muted)}
.pbar{display:inline-block;width:84px;height:6px;background:#f0f1f4;border-radius:3px;vertical-align:middle;margin-right:6px;overflow:hidden}
.pbar i{display:block;height:100%;background:var(--brand)}
.pbar.green i{background:var(--green)}
.pbar.red i{background:var(--red)}
.form{display:inline-flex;gap:3px}
.fb{display:inline-flex;width:17px;height:17px;border-radius:3px;align-items:center;justify-content:center;font-size:10px;font-weight:700;font-family:var(--mono)}
.fb.W{background:var(--green-soft);color:#076c4a}
.fb.D{background:#f1f3f5;color:#64748b}
.fb.L{background:var(--red-soft);color:#b03024}

/* chart panels */
.chart-svg{width:100%;height:auto;display:block}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;font-size:11px;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.legend i{width:10px;height:3px;border-radius:2px;display:inline-block}
.str-row{display:grid;grid-template-columns:92px 1fr 1fr;gap:8px;align-items:center;padding:3px 0;font-size:11px}
.str-row .tn{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.strt{position:relative;height:6px;background:#f3f4f6;border-radius:3px;overflow:hidden}
.strt i{position:absolute;top:0;bottom:0;border-radius:3px}
.str-row .val{display:none}
.str-head{display:grid;grid-template-columns:92px 1fr 1fr;gap:8px;font-size:10px;color:var(--muted);letter-spacing:.04em;margin-bottom:4px;font-family:var(--mono)}

/* metrics */
.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:20px}
.metric{border:1px solid var(--line);border-radius:6px;padding:14px 16px}
.metric small{display:block;font-size:11px;color:var(--muted);letter-spacing:.04em;margin-bottom:4px}
.metric b{font-family:var(--mono);font-size:24px;font-weight:600;display:block;line-height:1.2}
.metric span{font-size:11px;color:var(--muted)}
.metric.hl{border-color:var(--brand);background:linear-gradient(180deg,#faf6fb,#fff)}
.model-cmp{display:grid;grid-template-columns:96px 1fr 52px;gap:10px;align-items:center;font-size:12px;margin-bottom:8px}
.model-cmp .bar{height:8px;background:#f0f1f4;border-radius:4px;overflow:hidden}
.model-cmp .bar i{display:block;height:100%;background:var(--brand);border-radius:4px}
.model-cmp.market .bar i{background:#9aa5b1}
.model-cmp .v{font-family:var(--mono);text-align:right;font-weight:600}
.conf-matrix{width:100%;border-collapse:collapse;font-size:12px;font-family:var(--mono)}
.conf-matrix th,.conf-matrix td{border:1px solid var(--line);padding:7px 10px;text-align:center}
.conf-matrix th{background:#fafbfc;color:var(--muted);font-weight:600;font-size:11px}
.conf-matrix td.diag{background:var(--green-soft);font-weight:700}
.calib-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.pipeline{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:22px}
.pipe{border-top:2px solid var(--brand);padding:12px 2px 0}
.pipe small{font-family:var(--mono);font-size:10px;color:var(--brand);letter-spacing:.08em}
.pipe b{display:block;font-size:14px;margin:4px 0}
.pipe p{margin:0;font-size:12px;color:var(--ink2)}
.pipeline-note{font-size:12px;color:var(--muted);margin:-10px 0 22px}

/* awards */
.award-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.pl-table{width:100%;border-collapse:collapse;font-size:12px}
.pl-table th{font-size:10px;color:var(--muted);font-weight:600;letter-spacing:.03em;text-align:right;padding:0 6px 8px;border-bottom:1px solid var(--line2);white-space:nowrap}
.pl-table th:nth-child(2),.pl-table td:nth-child(2){text-align:left}
.pl-table td{padding:7px 6px;border-bottom:1px solid #f0f2f4;text-align:right;white-space:nowrap;font-family:var(--mono)}
.pl-table tr:last-child td{border-bottom:none}
.pl-table td.pname{text-align:left;font-family:var(--sans);white-space:normal;line-height:1.25}
.pl-table td.pname b{font-weight:600;font-size:13px;display:block}
.pl-table td.pname small{color:var(--muted);font-size:11px}
.pl-table tr.first td{background:#faf6fb}
.pl-table .odds{font-weight:600;color:var(--brand)}

/* recent */
.recent-wrap{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:6px}
.recent-row{display:grid;grid-template-columns:64px 1fr 54px 110px 66px;gap:10px;align-items:center;padding:8px 12px;border-bottom:1px solid #f0f2f4;font-size:12px}
.recent-row:last-child{border-bottom:none}
.recent-row .rd{font-family:var(--mono);font-size:11px;color:var(--muted)}
.recent-row .rm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.recent-row .rm b{font-weight:600}
.recent-row .rscore{font-family:var(--mono);text-align:center;font-weight:600}
.recent-row .rp{font-family:var(--mono);font-size:11px;color:var(--muted);text-align:right}
.tag-hit{font-size:10px;font-weight:600;padding:1px 6px;border-radius:3px;background:var(--green-soft);color:#076c4a;justify-self:end}
.tag-miss{font-size:10px;font-weight:600;padding:1px 6px;border-radius:3px;background:var(--red-soft);color:#b03024;justify-self:end}

/* featured review */
.rv-hero{display:grid;grid-template-columns:.85fr 1.15fr;gap:24px;align-items:start}
.rv-date{font-family:var(--mono);font-size:11px;color:var(--muted);letter-spacing:.04em;margin-bottom:10px}
.rv-score{display:grid;grid-template-columns:1fr auto 1fr;gap:14px;align-items:center;margin-bottom:12px}
.rv-team{display:flex;flex-direction:column;min-width:0}
.rv-team.a{text-align:right;align-items:flex-end}
.rv-team b{font-size:18px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.rv-team small{font-size:11px;color:var(--muted);font-family:var(--mono)}
.rv-num{font-family:var(--mono);font-size:40px;font-weight:600;line-height:1;letter-spacing:.02em;white-space:nowrap}
.rv-num small{font-size:20px;color:var(--muted);margin:0 4px}
.rv-tags{display:flex;flex-wrap:wrap;gap:6px}
.rv-tag{font-size:11px;font-weight:600;padding:2px 8px;border-radius:3px;background:var(--green-soft);color:#076c4a}
.rv-tag.warn{background:var(--amber-soft);color:#8a4b08}
.rv-tag.miss{background:var(--red-soft);color:#b03024}
.rv-points{margin:0;padding:0;list-style:none}
.rv-points li{padding:6px 0 6px 12px;border-left:2px solid var(--brand);margin-bottom:8px;font-size:12px;color:var(--ink2);line-height:1.55}
.rv-points li:last-child{margin-bottom:0}
.rv-sub{font-size:10px;font-weight:600;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;margin:14px 0 8px;font-family:var(--mono)}
.rv-tbl{width:100%;border-collapse:collapse;font-size:12px}
.rv-tbl th{font-size:10px;color:var(--muted);font-weight:600;letter-spacing:.03em;padding:0 6px 6px;border-bottom:1px solid var(--line2);text-align:right;white-space:nowrap}
.rv-tbl th:first-child,.rv-tbl td:first-child{text-align:left;padding-left:0}
.rv-tbl th:nth-child(4),.rv-tbl td:nth-child(4){text-align:left}
.rv-tbl td{padding:8px 6px;border-bottom:1px solid #f0f2f4;text-align:right;white-space:nowrap;font-family:var(--mono);vertical-align:middle}
.rv-tbl tr:last-child td{border-bottom:none}
.rv-tbl td.rl{font-family:var(--sans);font-weight:600}
.rv-tbl .am{display:block;font-size:10px;color:var(--muted)}
.rv-dual{display:flex;flex-direction:column;gap:3px;min-width:118px}
.rv-dual .drow{display:grid;grid-template-columns:30px 1fr 42px;gap:5px;align-items:center;font-size:10px;color:var(--muted)}
.rv-dual .dbar{height:5px;background:#f0f1f4;border-radius:3px;overflow:hidden}
.rv-dual .dbar i{display:block;height:100%;border-radius:3px}
.rv-dual .dbar i.mk{background:#9aa5b1}
.rv-dual .dbar i.md{background:var(--brand)}
.rv-tbl .drift{font-weight:600}
.rv-tbl .drift.up{color:#076c4a}
.rv-tbl .drift.dn{color:#b03024}
.rv-lines{display:flex;flex-direction:column;gap:8px}
.rv-line{border:1px solid var(--line);border-radius:5px;padding:9px 11px;font-size:12px}
.rv-line .lt{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:3px;flex-wrap:wrap}
.rv-line .lt b{font-weight:600}
.rv-line .lt span{font-family:var(--mono);font-size:11px;color:var(--muted)}
.rv-line p{margin:2px 0 0;font-size:11px;color:var(--ink2)}
.rv-hit-head{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;margin-bottom:12px}
.rv-hit-col{padding:10px 12px;border:1px solid var(--line);border-radius:5px}
.rv-hit-col.actual{border-color:var(--line2);background:#fafbfc}
.rv-hit-col small{display:block;font-size:10px;color:var(--muted);letter-spacing:.05em;margin-bottom:3px;font-family:var(--mono)}
.rv-hit-col b{display:block;font-size:16px;font-weight:700}
.rv-hit-col span{font-size:11px;color:var(--ink2);font-family:var(--mono)}
.rv-hit-badge{display:inline-flex;flex-direction:column;align-items:center;gap:4px;font-size:11px;font-weight:700;color:#076c4a;white-space:nowrap}
.rv-hit-badge i{width:34px;height:34px;border-radius:50%;background:var(--green-soft);display:flex;align-items:center;justify-content:center;font-style:normal;font-size:16px;color:var(--green);font-family:var(--mono)}
.rv-hit-badge.miss{color:#b03024}
.rv-hit-badge.miss i{background:var(--red-soft);color:#b03024}
.rv-meta{display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;font-size:11px;color:var(--ink2);margin-bottom:12px}
.rv-meta div{display:flex;justify-content:space-between;gap:8px;border-bottom:1px dashed var(--line);padding:4px 0}
.rv-meta b{font-family:var(--mono);font-weight:600;white-space:nowrap}
.rv-meta div.wide{grid-column:1/-1}
.rv-chart-mob{display:none}
.rv-checks{display:flex;flex-direction:column;gap:6px}
.rv-check{display:grid;grid-template-columns:auto 1fr auto;gap:8px;align-items:center;font-size:11px;padding:6px 8px;border:1px solid var(--line);border-radius:4px}
.rv-check .nm{font-weight:600}
.rv-check .pk{color:var(--muted)}
.rv-check .st{font-weight:700;font-size:10px;padding:1px 7px;border-radius:3px}
.rv-check.ok .st{background:var(--green-soft);color:#076c4a}
.rv-check.no .st{background:var(--red-soft);color:#b03024}
.rv-chart-note{font-size:11px;color:var(--muted);margin-top:8px;line-height:1.55}
.rv-facts{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.rv-fact{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:4px 9px;color:var(--ink2)}
.rv-fact b{font-family:var(--mono);color:var(--ink);margin-left:5px}
.rv-events{margin-top:14px;border-top:1px solid var(--line);padding-top:10px;display:flex;flex-direction:column;gap:6px}
.rv-ev{display:grid;grid-template-columns:44px 1fr 46px 70px 122px;gap:10px;align-items:center;font-size:12px;padding:6px 8px;border-radius:4px;background:#fafbfc}
.rv-ev .mn{font-family:var(--mono);font-weight:600;color:var(--muted)}
.rv-ev .who{min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rv-ev .who b{font-weight:600}
.rv-ev .who small{color:var(--muted);font-size:11px;margin-left:6px}
.rv-ev .who .tt{font-size:10px;font-weight:600;padding:1px 5px;border-radius:3px;margin-left:6px}
.rv-ev .who .tt.h{background:var(--brand-soft);color:var(--brand)}
.rv-ev .who .tt.a{background:var(--green-soft);color:#076c4a}
.rv-ev .sc{font-family:var(--mono);font-weight:700;text-align:center}
.rv-ev .sw{font-family:var(--mono);font-weight:600;text-align:right}
.rv-ev .sw.up{color:var(--brand)}
.rv-ev .sw.dn{color:#b03024}
.rv-ev .pp{font-family:var(--mono);font-size:11px;color:var(--muted);text-align:right}
.rv-impact-grid{display:grid;grid-template-columns:1.05fr .95fr;gap:24px}
.rv-stat-head{display:grid;grid-template-columns:46px 1fr 140px 1fr 46px;gap:8px;font-size:11px;font-weight:600;margin-bottom:8px;color:var(--ink2)}
.rv-stat-head span:first-child{text-align:right}
.rv-stat-head span:nth-child(3){text-align:center;color:var(--muted);font-weight:600}
.rv-stat-row{display:grid;grid-template-columns:46px 1fr 140px 1fr 46px;gap:8px;align-items:center;font-size:11px;margin-bottom:7px}
.rv-stat-row .vl{font-family:var(--mono);text-align:right;font-weight:600}
.rv-stat-row .vr{font-family:var(--mono);text-align:left;font-weight:600}
.rv-stat-row .sl{text-align:center;color:var(--muted);font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rv-bp{height:7px;background:#f0f1f4;border-radius:3px;overflow:hidden}
.rv-bp.h i{display:block;height:100%;background:var(--brand);margin-left:auto}
.rv-bp.a i{display:block;height:100%;background:var(--green)}
.rv-xg{margin-top:14px;border:1px solid var(--line);border-radius:5px;padding:12px 14px;background:#fafbfc}
.rv-xg .xt{font-size:12px;font-weight:600;margin-bottom:6px}
.rv-xg p{margin:8px 0 0;font-size:11px;color:var(--ink2);line-height:1.55}
.rv-imp{margin-bottom:12px}
.rv-imp-top{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:4px}
.rv-imp-top .k{font-size:10px;color:var(--muted);border:1px solid var(--line);border-radius:3px;padding:1px 6px;margin-right:6px;font-family:var(--mono);white-space:nowrap}
.rv-imp-top .f{font-size:12px;font-weight:600;word-break:keep-all}
.rv-imp-top .val{font-family:var(--mono);font-weight:700;white-space:nowrap}
.rv-imp-top .val.up{color:var(--brand)}
.rv-imp-top .val.dn{color:#b03024}
.rv-imp .d{font-size:11px;color:var(--muted);margin-bottom:4px}
.rv-imp .track i.up{background:var(--brand)}
.rv-imp .track i.dn{background:#b03024}
.cr-form{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;border:1px solid var(--line);border-radius:5px;padding:10px 14px;margin-bottom:14px;background:#fafbfc}
.cr-fside{display:flex;flex-direction:column;gap:2px;min-width:0}
.cr-fside.a{text-align:right;align-items:flex-end}
.cr-fside small{font-size:10px;color:var(--muted);font-family:var(--mono);letter-spacing:.05em}
.cr-fside b{font-family:var(--mono);font-size:18px;font-weight:600}
.cr-vs{font-size:10px;font-family:var(--mono);color:var(--muted);border:1px solid var(--line);border-radius:50%;width:28px;height:28px;display:flex;align-items:center;justify-content:center}
.cr-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.cr-card{border:1px solid var(--line);border-radius:6px;padding:14px;min-width:0}
.cr-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.cr-head b{font-size:14px;font-weight:700}
.cr-head small{display:block;font-size:10px;color:var(--muted);font-family:var(--mono);margin-top:2px}
.cr-verdict{font-size:10px;font-weight:700;padding:2px 7px;border-radius:3px;background:var(--brand-soft);color:var(--brand);white-space:nowrap}
.cr-verdict.warn{background:var(--amber-soft);color:#8a4b08}
.cr-verdict.miss{background:var(--red-soft);color:#b03024}
.cr-kpis{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.cr-kpis span{font-size:10px;color:var(--muted);border:1px solid var(--line);border-radius:4px;padding:2px 7px;white-space:nowrap}
.cr-kpis b{font-family:var(--mono);color:var(--ink);margin-left:3px}
.cr-subs{display:flex;flex-direction:column;gap:6px}
.cr-sub{display:grid;grid-template-columns:38px 1fr auto;gap:4px 10px;align-items:center;font-size:11px;padding:7px 9px;border-radius:4px;background:#fafbfc}
.cr-sub .mn{font-family:var(--mono);font-weight:700;color:var(--muted)}
.cr-sub .sw{min-width:0;display:flex;flex-wrap:wrap;gap:2px 6px;align-items:baseline}
.cr-sub .sw b{font-weight:600;word-break:break-word}
.cr-sub .sw b.in{color:#076c4a}
.cr-sub .sw b.out{color:var(--ink2);font-weight:500}
.cr-sub .sw .ar{font-size:10px;color:var(--muted)}
.cr-sub .st{font-size:10px;font-family:var(--mono);padding:1px 6px;border-radius:3px;background:#eef0f3;color:var(--ink2);white-space:nowrap}
.cr-sub .st.lead{background:var(--green-soft);color:#076c4a}
.cr-sub .st.trail{background:var(--red-soft);color:#b03024}
.cr-sub .ef{grid-column:2/-1;font-size:10px;font-family:var(--mono);color:var(--muted)}
.cr-sub .ef i{font-style:normal;font-weight:600}
.cr-sub .ef i.up{color:var(--brand)}
.cr-sub .ef i.dn{color:#b03024}
.cr-notes{margin:0;padding:0;list-style:none}
.cr-notes li{font-size:11.5px;color:var(--ink2);line-height:1.55;padding:4px 0 4px 10px;border-left:2px solid var(--line2);margin-bottom:5px}
.cr-notes li:last-child{margin-bottom:0}
.cr-players{display:flex;flex-direction:column;gap:6px}
.cr-pl{border:1px solid var(--line);border-radius:4px;padding:7px 9px}
.cr-pl-top{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 6px}
.cr-pl-top b{font-size:12px;font-weight:600}
.cr-pl-top small{font-size:10px;color:var(--muted);font-family:var(--mono)}
.cr-chip{font-size:10px;font-weight:600;padding:0 5px;border-radius:3px;background:#eef0f3;color:var(--ink2);font-family:var(--mono);white-space:nowrap}
.cr-chip.g{background:var(--brand-soft);color:var(--brand)}
.cr-chip.a{background:var(--green-soft);color:#076c4a}
.cr-chip.card{background:var(--amber-soft);color:#8a4b08}
.cr-pl-line{font-size:11px;color:var(--ink2);line-height:1.5;margin-top:3px}
.cr-summary{border:1px solid var(--line);border-radius:6px;padding:12px 14px;background:#fafbfc;margin-top:14px}
.cr-summary .rv-sub{margin-top:0}
.cr-summary p{margin:0 0 5px;font-size:11.5px;color:var(--ink2);line-height:1.6}
.cr-summary p:last-child{margin-bottom:0}

/* footer */
.site-foot{margin-top:56px;border-top:1px solid var(--line);padding:28px 0 36px;color:var(--muted);font-size:12px}
.foot-inner{display:flex;justify-content:space-between;gap:24px;flex-wrap:wrap}
.site-foot p{margin:0 0 6px;max-width:74ch}
.site-foot b{color:var(--ink2);font-weight:600}

@media (max-width:960px){
  .hero-grid{grid-template-columns:1fr;gap:28px}
  .hero h1{font-size:36px}
  .grid-2,.grid-2-asym,.award-grid,.calib-grid{grid-template-columns:1fr}
  .matches-grid{grid-template-columns:1fr}
  .metric-grid{grid-template-columns:repeat(2,1fr)}
  .pipeline{grid-template-columns:repeat(2,1fr)}
  .sec-head{flex-direction:column;align-items:flex-start;gap:8px}
  .sec-note{text-align:left}
  .rv-hero,.rv-impact-grid,.cr-grid{grid-template-columns:1fr}
  .rv-hero{gap:18px}
}
@media (max-width:640px){
  .wrap{padding:0 16px}
  .tb-inner{padding:0 16px;height:52px;gap:12px}
  .logo-text small{display:none}
  .tb-meta{display:none}
  .hero{padding:36px 0 28px}
  .hero h1{font-size:30px}
  .lede{font-size:14px}
  .hero-stats{grid-template-columns:repeat(2,1fr)}
  .hstat{padding:10px 10px 10px 0}
  .hstat b{font-size:18px}
  .sec{padding:36px 0 6px}
  .sec-head h2{font-size:22px}
  .detail-grid{grid-template-columns:1fr}
  .metric-grid{gap:10px}
  .metric b{font-size:20px}
  .pipeline{grid-template-columns:1fr}
  .recent-row{grid-template-columns:52px 1fr 44px 60px 46px;gap:6px;padding:8px 10px}
  .recent-row .rp{display:none}
  .hide-sm{display:none}
  .team b{font-size:15px}
  .rv-num{font-size:32px}
  .rv-team b{font-size:15px}
  .rv-meta{grid-template-columns:1fr}
  .rv-hit-head{gap:8px}
  .rv-hit-col b{font-size:14px}
  .rv-ev{grid-template-columns:38px 1fr 40px 60px;gap:6px}
  .rv-ev .pp{display:none}
  .rv-stat-row,.rv-stat-head{grid-template-columns:34px 1fr 92px 1fr 34px;gap:6px}
  .rv-stat-head{display:none}
  .cr-sub{grid-template-columns:34px 1fr;gap:4px 8px}
  .cr-sub .st{grid-column:2;justify-self:start}
  .rv-chart-desk{display:none}
  .rv-chart-mob{display:block}
}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style>
</head>
<body id="top">

<header class="topbar">
  <div class="tb-inner">
    <a class="logo" href="#top">
      <span class="logo-mark">PL</span>
      <span class="logo-text"><b>英超预测</b><small>Premier League 2026-27 · 数据实验室</small></span>
    </a>
    <nav class="nav">
      <a href="#predictions">赛程预测</a>
      <a href="#review">重点复盘</a>
      <a href="#teams">积分与数据</a>
      <a href="#title">冠军赔率</a>
      <a href="#awards">金靴与助攻</a>
      <a href="#model">模型回测</a>
    </nav>
    <div class="tb-meta"><span class="live-dot"></span><span id="gen-time">—</span></div>
  </div>
</header>

<section class="hero">
  <div class="wrap hero-grid">
    <div>
      <div class="eyebrow">Premier League 2026-27 · Forecast Lab</div>
      <h1>英超 <em>2026-27</em><br>赛季预测与数据分析</h1>
      <p class="lede">沿用「Elo 评分 + 泊松攻防模型 + 机器学习集成 + 六智能体共识」算法框架，对标实时市场赔率，逐场预测英超未开赛比赛，并通过 20,000 次蒙特卡洛模拟给出夺冠、前四、降级与金靴、助攻王赔率。</p>
      <div class="hero-stats" id="hero-stats"></div>
    </div>
    <aside class="hero-right" id="hero-right"></aside>
  </div>
</section>

<section class="sec" id="predictions">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">01 · Match Forecasts</div>
        <h2>赛程预测</h2>
        <p>仅预测英超比赛。每场给出胜平负概率、最可能比分、模型公平赔率与市场平均/最优赔率的对比，以及六大智能体的辩论投票与加权共识。</p>
      </div>
      <div class="sec-note" id="pred-note"></div>
    </div>
    <div id="value-block"></div>
    <div class="tabs" id="round-tabs"></div>
    <div id="round-panels"></div>
  </div>
</section>

<section class="sec" id="review">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">02 · Featured Match Review</div>
        <h2>重点比赛复盘</h2>
        <p>选取一场已完赛焦点战：先看赛前市场赔率从开盘到收盘的变化，再对照模型预测的命中情况，还原比赛进程中的实时胜率摆动，拆解关键数据对结果的实际影响程度，最后进行教练战术复盘——逐笔检视双方主帅的阵型选择、换人时机与调整效果，并评估关键球员表现。</p>
      </div>
      <div class="sec-note" id="review-note"></div>
    </div>
    <div id="review-body"></div>
  </div>
</section>

<section class="sec" id="teams">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">03 · Standings &amp; Team Data</div>
        <h2>积分榜与球队数据</h2>
        <p>基于已完赛 155 场的实时积分榜，结合预期进球（xG / xGA）、状态走势、Elo 评分与泊松模型攻防强度，全面刻画每支球队的战力。</p>
      </div>
      <div class="sec-note">数据截至 <span id="table-note"></span></div>
    </div>
    <div class="tbl-wrap" style="margin-bottom:18px"><div id="table-main"></div></div>
    <div class="grid-2-asym" style="margin-bottom:18px">
      <div class="panel">
        <div class="panel-h"><b>xG / xGA 攻防象限</b><small>场均 · 横轴越靠右进攻越强，纵轴越靠上防守越稳（xGA 越低）</small></div>
        <div id="chart-scatter"></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>积分走势</b><small>前 8 名 · 按已完成场次累计</small></div>
        <div id="chart-progression"></div>
        <div class="legend" id="legend-prog"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <div class="panel-h"><b>泊松模型攻防强度</b><small>1.00 = 联赛平均 · 左：进攻 右：防守</small></div>
        <div id="chart-strength"></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>每周总进球数</b><small>2026-27 赛季 · 按比赛周统计</small></div>
        <div id="chart-goals-week"></div>
      </div>
    </div>
  </div>
</section>

<section class="sec" id="title">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">04 · Title &amp; Season Odds</div>
        <h2>夺冠与降级赔率</h2>
        <p>基于当前积分与模型攻防参数，对剩余 225 场赛程进行 20,000 次蒙特卡洛模拟，得到各队夺冠、前四（欧冠资格）、前五与降级的概率及对应公平赔率（1 / 概率）。</p>
      </div>
      <div class="sec-note">模拟次数 20,000 · 剩余 225 场</div>
    </div>
    <div class="panel" style="margin-bottom:18px">
      <div class="panel-h"><b>夺冠概率 · 前 10</b><small>公平赔率 = 1 / 夺冠概率</small></div>
      <div id="chart-title"></div>
    </div>
    <div class="tbl-wrap"><div id="table-title"></div></div>
  </div>
</section>

<section class="sec" id="awards">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">05 · Player Awards</div>
        <h2>金靴与助攻王赔率</h2>
        <p>以球员本季进球/助攻效率、出场数、所在球队进攻强度与剩余场次为参数，对候选球员剩余赛季表现进行 20,000 次蒙特卡洛模拟，给出获奖概率与公平赔率。</p>
      </div>
      <div class="sec-note">模拟次数 20,000 · 候选 Top 25</div>
    </div>
    <div class="award-grid">
      <div class="panel">
        <div class="panel-h"><b>金靴赔率 · Golden Boot</b><small>当前进球 / 预测终值 / 获奖概率 / 公平赔率</small></div>
        <div style="overflow-x:auto"><div id="table-gb"></div></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>助攻王赔率 · Playmaker</b><small>当前助攻 / 预测终值 / 获奖概率 / 公平赔率</small></div>
        <div style="overflow-x:auto"><div id="table-assist"></div></div>
      </div>
    </div>
  </div>
</section>

<section class="sec" id="model">
  <div class="wrap">
    <div class="sec-head">
      <div>
        <div class="kicker">06 · Model &amp; Backtest</div>
        <h2>模型框架与回测</h2>
        <p>回测采用严格的时间顺序 walk-forward：每场比赛只使用此前已完赛的数据训练/拟合，覆盖本赛季全部 155 场完赛，并与市场平均赔率基准对比。</p>
      </div>
      <div class="sec-note" id="model-note"></div>
    </div>
    <div class="pipeline" id="pipeline"></div>
    <div class="pipeline-note" id="pipeline-note"></div>
    <div class="metric-grid" id="bt-metrics"></div>
    <div class="grid-2" style="margin-bottom:18px">
      <div class="panel">
        <div class="panel-h"><b>各模型准确率对比</b><small>本赛季 155 场</small></div>
        <div id="model-cmp"></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>混淆矩阵</b><small>实际 ↓ / 预测 →</small></div>
        <div id="conf-matrix"></div>
      </div>
    </div>
    <div class="calib-grid" style="margin-bottom:18px">
      <div class="panel">
        <div class="panel-h"><b>置信度分桶准确率</b><small>按预测最大概率分桶</small></div>
        <div id="conf-buckets"></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>概率校准曲线</b><small>预测概率 vs 实际发生频率</small></div>
        <div id="chart-calibration"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <div class="panel-h"><b>智能体业绩排行榜</b><small>基于本赛季回测 · 权重按准确率归一化</small></div>
        <div id="agent-board"></div>
      </div>
      <div class="panel">
        <div class="panel-h"><b>近期赛果回测</b><small>模型预测 vs 实际结果 · 最新 24 场</small></div>
        <div class="recent-wrap" id="recent-list"></div>
      </div>
    </div>
  </div>
</section>

<footer class="site-foot">
  <div class="wrap foot-inner">
    <div>
      <p><b>英超 2026-27 预测系统</b> · 数据来源：football-data.co.uk（赛果 / xG / 历史赔率）、ESPN（实时比分 / 榜单）、The Odds API（英超市场赔率）。</p>
      <p>所有概率、赔率与模拟结果均由统计模型生成，仅供研究与娱乐参考，不构成任何投注建议。足球比赛存在高度不确定性，请理性看待预测结果。</p>
    </div>
    <div class="num" id="foot-meta"></div>
  </div>
</footer>

<script>
window.__EPL__ = __DATA__;
</script>
<script>
(function(){
"use strict";
var D = window.__EPL__;
var C = {H:"#37003c", D:"#9aa5b1", A:"#0e9f6e", brand:"#37003c", green:"#0e9f6e", line:"#e6e9ed"};
var LAB = {H:"主胜", D:"平局", A:"客胜"};
var TEAM_COLORS = ["#37003c","#0e9f6e","#2563eb","#d97706","#db2777","#7c3aed","#0891b2","#64748b"];
var POS_CN = {"Forward":"前锋","Midfielder":"中场","Defender":"后卫","Goalkeeper":"门将"};

function esc(s){ return String(s==null?"":s).replace(/[&<>"]/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c];}); }
function pct(x,d){ if(x==null) return "—"; return (x*100).toFixed(d==null?1:d)+"%"; }
function odds(o){ if(o==null) return "—"; return Number(o).toFixed(2); }
function $(id){ return document.getElementById(id); }

/* ---------- hero ---------- */
function renderHero(){
  var o = D.overview, m = D.meta;
  $("gen-time").textContent = "更新 " + m.generated_cst;
  $("hero-stats").innerHTML =
    '<div class="hstat"><small>已赛 / 总场次</small><b>'+o.matches_played+'<span class="muted" style="font-size:13px">/'+o.matches_total+'</span></b></div>'+
    '<div class="hstat"><small>剩余赛程</small><b>'+o.remaining+'<span class="muted" style="font-size:13px"> 场</span></b></div>'+
    '<div class="hstat"><small>回测准确率</small><b>'+pct(o.accuracy)+'</b><span> 市场基准 '+pct(o.baseline_market_accuracy)+'</span></div>'+
    '<div class="hstat"><small>下一场开球</small><b style="font-size:18px">'+(o.next_kickoff_cst||"—")+'</b><span> 北京时间</span></div>';
  var top = D.title_sim.slice(0,4);
  var maxp = top[0].p_title || 1;
  var html = '<div class="hr-title"><b>夺冠概率 TOP 4</b><small>SIM × '+(m.sim_n||20000).toLocaleString()+'</small></div>';
  top.forEach(function(t,i){
    html += '<div class="mini-row"><span class="rk">'+(i+1)+'</span>'+
      '<div class="nm"><b>'+esc(t.cn)+'</b><small>'+t.pts+'分</small>'+
      '<div class="track" style="margin-top:4px"><i style="width:'+Math.max(2,t.p_title/maxp*100)+'%"></i></div></div>'+
      '<span class="pct">'+pct(t.p_title)+'</span></div>';
  });
  $("hero-right").innerHTML = html;
}

/* ---------- match cards ---------- */
function probBarHTML(p){
  return '<div class="prob-bar">'+
    '<i class="h" style="width:'+(p.H*100).toFixed(1)+'%"></i>'+
    '<i class="d" style="width:'+(p.D*100).toFixed(1)+'%"></i>'+
    '<i class="a" style="width:'+(p.A*100).toFixed(1)+'%"></i></div>'+
    '<div class="prob-nums"><span>主胜 '+pct(p.H,0)+'</span><span>平局 '+pct(p.D,0)+'</span><span>客胜 '+pct(p.A,0)+'</span></div>';
}
function miniCompRow(label, arr, color){
  return '<div class="comp-row"><span>'+label+'</span><div class="track"><i style="width:'+(arr[0]*100).toFixed(1)+'%;background:'+color+'"></i></div><span class="v">'+pct(arr[0],0)+'</span></div>';
}
function matchCard(m){
  var p = m.probs, val = m.value, mk = m.market;
  var vcls = val.has_value ? " val" : "";
  var predCls = m.pred_result === "H" ? "" : (m.pred_result === "D" ? " d" : " a");
  var oddsCells = ["H","D","A"].map(function(k){
    var cellCls = (val.has_value && val.pick === k) ? " val" : "";
    var badge = (val.has_value && val.pick === k) ? '<span class="vbadge">+'+pct(val.edge,1)+'</span>' : "";
    return '<div class="ocell'+cellCls+'">'+badge+
      '<div class="ol">'+LAB[k]+'</div>'+
      '<div class="ov">'+odds(m.fair_odds[k])+'</div>'+
      '<div class="om">市场 '+odds(mk.avg_odds[k])+' · 最优 '+odds(mk.best_odds[k])+'</div></div>';
  }).join("");
  var agentDots = m.agents.map(function(a){
    var cls = a.pick === "H" ? "h" : (a.pick === "D" ? "d" : "a");
    return '<span class="agent-dot '+cls+'" title="'+esc(a.name)+' · '+LAB[a.pick]+' '+pct(a.conf,0)+'"><i style="background:'+a.color+'"></i>'+a.pick+'</span>';
  }).join("");
  var compRows =
    '<div class="comp-row"><span>Elo</span><div class="track"><i style="width:'+(m.components.elo[0]*100).toFixed(1)+'%;background:#37003c"></i></div><span class="v">'+pct(m.components.elo[0],0)+'</span></div>'+
    '<div class="comp-row"><span>泊松</span><div class="track"><i style="width:'+(m.components.poisson[0]*100).toFixed(1)+'%;background:#0e9f6e"></i></div><span class="v">'+pct(m.components.poisson[0],0)+'</span></div>'+
    '<div class="comp-row"><span>ML集成</span><div class="track"><i style="width:'+(m.components.ml[0]*100).toFixed(1)+'%;background:#d97706"></i></div><span class="v">'+pct(m.components.ml[0],0)+'</span></div>'+
    '<div class="small muted" style="margin-top:4px">主胜概率对比（平局/客胜见各组件原始值）</div>';
  var agentTbl = '<table class="agent-tbl">'+m.agents.map(function(a){
    return '<tr><td><span class="aname"><i class="dot" style="background:'+a.color+'"></i>'+esc(a.name)+'</span></td>'+
      '<td class="pick">'+LAB[a.pick]+'</td><td class="pconf">'+pct(a.conf,0)+' · w '+a.weight.toFixed(2)+'</td></tr>';
  }).join("")+'</table>';
  var scores = m.score_probs.top_scores.map(function(s,i){
    return '<span class="chip"'+(i===0?' style="border-color:#37003c"':'')+'><b>'+s.score+'</b> '+pct(s.p,1)+'</span>';
  }).join("");
  var factors = '<ul class="factors">'+m.factors.map(function(f){return '<li>'+esc(f)+'</li>';}).join("")+'</ul>';
  var drift = "";
  if (m.drift){ drift = '<div class="drift">赔率快照变动：主胜 '+(m.drift.H*100).toFixed(1)+'pp · 平局 '+(m.drift.D*100).toFixed(1)+'pp · 客胜 '+(m.drift.A*100).toFixed(1)+'pp</div>'; }

  return '<article class="match">'+
    '<div class="m-top"><span>'+m.kickoff_cst+' 北京时间</span><span class="m-tag">'+esc(m.home_full)+' vs '+esc(m.away_full)+'</span></div>'+
    '<div class="m-teams">'+
      '<div class="team h"><b>'+esc(m.home_cn)+'</b><small>#'+m.home_rank+' · '+m.home_pts+'分</small></div>'+
      '<div class="m-vs"><span class="pred-pill'+predCls+'">'+m.pred_label+'</span><span class="score">'+m.pred_score[0]+'-'+m.pred_score[1]+'</span></div>'+
      '<div class="team a"><b>'+esc(m.away_cn)+'</b><small>#'+m.away_rank+' · '+m.away_pts+'分</small></div>'+
    '</div>'+
    probBarHTML(p) +
    '<div class="odds-row">'+oddsCells+'</div>'+
    '<div class="cons-line"><b>共识 '+esc(m.consensus.pick_zh)+'</b><span class="muted">· 票数 主'+m.consensus.votes.H+'/平'+m.consensus.votes.D+'/客'+m.consensus.votes.A+'</span><span style="flex:1"></span>'+agentDots+'</div>'+
    '<details><summary>展开详细分析</summary>'+
      '<div class="detail-grid">'+
        '<div class="d-block"><h5>模型组件 · 主胜概率</h5>'+compRows+'</div>'+
        '<div class="d-block"><h5>最可能比分（泊松模型）</h5><div class="chips">'+scores+'</div><div class="small muted" style="margin-top:6px">预期进球 '+m.exp_goals.home+' : '+m.exp_goals.away+' · 模型置信度 '+pct(m.confidence,0)+'</div></div>'+
        '<div class="d-block"><h5>六大智能体投票</h5>'+agentTbl+'</div>'+
        '<div class="d-block"><h5>关键因子</h5>'+factors+'</div>'+
      '</div>'+drift+
    '</details>'+
  '</article>';
}

function renderPredictions(){
  var all = [];
  D.rounds.forEach(function(r,i){ r.matches.forEach(function(m){ m._round = i; all.push(m); }); });
  $("pred-note").innerHTML = "共预测 " + all.length + " 场<br>模型权重 Elo " + (D.meta.weights.elo*100).toFixed(0) + "% · 泊松 " + (D.meta.weights.poisson*100).toFixed(0) + "% · ML " + (D.meta.weights.ml*100).toFixed(0) + "%";
  // value strip
  var vals = all.filter(function(m){ return m.value.has_value; }).sort(function(a,b){ return b.value.edge - a.value.edge; }).slice(0,5);
  var vh = '<div class="vlabel">价值信号 · 模型概率高于市场隐含概率</div><div class="value-strip">';
  if (!vals.length){ vh += '<span class="small muted">当前无显著价值信号</span>'; }
  vals.forEach(function(m){
    vh += '<span class="vchip"><b>'+esc(m.home_cn)+' vs '+esc(m.away_cn)+'</b> '+LAB[m.value.pick]+' <span class="edge">+'+pct(m.value.edge,1)+'</span>'+
      '<span class="muted num">EV '+(m.value.ev>=0?'+':'')+m.value.ev.toFixed(2)+'</span></span>';
  });
  vh += '</div>';
  $("value-block").innerHTML = vh;
  // tabs
  $("round-tabs").innerHTML = D.rounds.map(function(r,i){
    return '<button class="tab'+(i===0?' on':'')+'" data-round="'+i+'">'+esc(r.name)+' · '+r.matches.length+' 场</button>';
  }).join("");
  $("round-panels").innerHTML = D.rounds.map(function(r,i){
    return '<div class="round-panel'+(i===0?' on':'')+'" data-panel="'+i+'"><div class="matches-grid">'+
      r.matches.map(matchCard).join("")+'</div></div>';
  }).join("");
  Array.prototype.forEach.call(document.querySelectorAll("#round-tabs .tab"), function(btn){
    btn.addEventListener("click", function(){
      var idx = btn.getAttribute("data-round");
      Array.prototype.forEach.call(document.querySelectorAll("#round-tabs .tab"), function(b){ b.classList.remove("on"); });
      btn.classList.add("on");
      Array.prototype.forEach.call(document.querySelectorAll("#round-panels .round-panel"), function(p){
        p.classList.toggle("on", p.getAttribute("data-panel") === idx);
      });
    });
  });
}

/* ---------- tables ---------- */
function formHTML(form){
  return '<span class="form">'+form.map(function(f){ return '<span class="fb '+f+'">'+f+'</span>'; }).join("")+'</span>';
}
function renderTable(){
  $("table-note").textContent = D.meta.generated_cst + " 北京时间";
  var rows = D.table.map(function(t){
    var cls = t.rank <= 4 ? " zone-ucl" : (t.rank >= 18 ? " zone-releg" : "");
    return '<tr class="'+cls+'">'+
      '<td><span class="rk">'+t.rank+'</span></td>'+
      '<td class="team-cell"><b>'+esc(t.cn)+'</b><small>'+esc(t.full)+'</small></td>'+
      '<td class="num">'+t.played+'</td>'+
      '<td class="num">'+t.won+'</td><td class="num">'+t.drawn+'</td><td class="num">'+t.lost+'</td>'+
      '<td class="num">'+t.gf+'</td><td class="num">'+t.ga+'</td><td class="num">'+(t.gd>0?'+':'')+t.gd+'</td>'+
      '<td class="num" style="font-weight:700">'+t.pts+'</td>'+
      '<td>'+formHTML(t.form)+'</td>'+
      '<td class="num hide-sm">'+(t.xg_pg==null?'—':t.xg_pg.toFixed(2))+'</td>'+
      '<td class="num hide-sm">'+(t.xga_pg==null?'—':t.xga_pg.toFixed(2))+'</td>'+
      '<td class="num hide-sm">'+(t.xgd_pg==null?'—':(t.xgd_pg>0?'+':'')+t.xgd_pg.toFixed(2))+'</td>'+
      '<td class="num hide-sm">'+t.elo.toFixed(0)+'</td>'+
      '<td class="num hide-sm">'+t.home.w+'-'+t.home.d+'-'+t.home.l+' <span class="muted">('+t.home.pts+')</span></td>'+
      '<td class="num hide-sm">'+t.away.w+'-'+t.away.d+'-'+t.away.l+' <span class="muted">('+t.away.pts+')</span></td>'+
    '</tr>';
  }).join("");
  $("table-main").innerHTML = '<table class="data"><thead><tr>'+
    '<th>#</th><th>球队</th><th>场</th><th>胜</th><th>平</th><th>负</th><th>进</th><th>失</th><th>净</th><th>积分</th><th>近5场</th>'+
    '<th class="hide-sm">xG/场</th><th class="hide-sm">xGA/场</th><th class="hide-sm">xGD/场</th><th class="hide-sm">Elo</th><th class="hide-sm">主场</th><th class="hide-sm">客场</th>'+
    '</tr></thead><tbody>'+rows+'</tbody></table>';
}

/* ---------- SVG charts ---------- */
function svgScatter(data){
  var W=620,H=400,ml=44,mr=22,mt=18,mb=44;
  if(!data.length) return '<div class="muted small">暂无 xG 数据</div>';
  var xs=data.map(function(d){return d.xg_pg;}), ys=data.map(function(d){return d.xga_pg;});
  var xmin=Math.min.apply(null,xs)-0.15, xmax=Math.max.apply(null,xs)+0.15;
  var ymin=Math.min.apply(null,ys)-0.15, ymax=Math.max.apply(null,ys)+0.15;
  var sx=function(v){ return ml+(v-xmin)/(xmax-xmin)*(W-ml-mr); };
  var sy=function(v){ return mt+(v-ymin)/(ymax-ymin)*(H-mt-mb); };
  var med=function(a){ var b=a.slice().sort(function(p,q){return p-q;}); return b[Math.floor(b.length/2)]; };
  var mx=med(xs), my=med(ys);
  var out='<svg class="chart-svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="xG 与 xGA 散点图">';
  // grid
  for(var i=0;i<=4;i++){
    var gy=ymin+(ymax-ymin)*i/4, gx=xmin+(xmax-xmin)*i/4;
    out+='<line x1="'+ml+'" y1="'+sy(gy)+'" x2="'+(W-mr)+'" y2="'+sy(gy)+'" stroke="#f0f2f4"/>';
    out+='<text x="'+(ml-6)+'" y="'+(sy(gy)+3)+'" text-anchor="end" font-size="10" fill="#9aa5b1" font-family="monospace">'+gy.toFixed(1)+'</text>';
    out+='<text x="'+sx(gx)+'" y="'+(H-mb+16)+'" text-anchor="middle" font-size="10" fill="#9aa5b1" font-family="monospace">'+gx.toFixed(1)+'</text>';
  }
  out+='<line x1="'+sx(mx)+'" y1="'+mt+'" x2="'+sx(mx)+'" y2="'+(H-mb)+'" stroke="#cfd5dc" stroke-dasharray="3 3"/>';
  out+='<line x1="'+ml+'" y1="'+sy(my)+'" x2="'+(W-mr)+'" y2="'+sy(my)+'" stroke="#cfd5dc" stroke-dasharray="3 3"/>';
  out+='<text x="'+(W-mr-4)+'" y="'+(mt+12)+'" text-anchor="end" font-size="10" fill="#74808c">攻强守稳 ↗</text>';
  out+='<text x="'+(ml+4)+'" y="'+(mt+12)+'" font-size="10" fill="#74808c">守稳攻弱</text>';
  out+='<text x="'+(W-mr-4)+'" y="'+(H-mb-6)+'" text-anchor="end" font-size="10" fill="#74808c">攻强守弱</text>';
  out+='<text x="'+(ml+4)+'" y="'+(H-mb-6)+'" font-size="10" fill="#74808c">攻守皆弱</text>';
  data.forEach(function(d){
    var cx=sx(d.xg_pg), cy=sy(d.xga_pg);
    var col = d.rank<=4 ? "#37003c" : (d.rank>=18 ? "#c0392b" : "#0e9f6e");
    out+='<g><title>'+esc(d.cn)+' · xG/场 '+d.xg_pg.toFixed(2)+' · xGA/场 '+d.xga_pg.toFixed(2)+' · '+d.pts+'分</title>';
    out+='<circle cx="'+cx+'" cy="'+cy+'" r="5.5" fill="'+col+'" fill-opacity=".82"/>';
    out+='<text x="'+(cx+8)+'" y="'+(cy+3.5)+'" font-size="10.5" fill="#3d4752">'+esc(d.cn)+'</text></g>';
  });
  out+='<text x="'+(W-mr)+'" y="'+(H-6)+'" text-anchor="end" font-size="10" fill="#74808c">xG / 90 →</text>';
  out+='<text x="12" y="'+(mt+8)+'" font-size="10" fill="#74808c" transform="rotate(-90 12 '+(mt+8)+')">xGA / 90（越上越稳）</text>';
  out+='</svg>';
  return out;
}
function svgProgression(prog){
  var W=620,H=300,ml=34,mr=14,mt=14,mb=28;
  var maxgw=prog.max_gw;
  var maxy=0;
  prog.series.forEach(function(s){ s.pts.forEach(function(p){ if(p!=null && p>maxy) maxy=p; }); });
  maxy=Math.max(10, Math.ceil(maxy/10)*10);
  var sx=function(g){ return ml+g/maxgw*(W-ml-mr); };
  var sy=function(v){ return H-mb-(v/maxy)*(H-mt-mb); };
  var out='<svg class="chart-svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="积分走势">';
  for(var y=0;y<=maxy;y+=10){
    out+='<line x1="'+ml+'" y1="'+sy(y)+'" x2="'+(W-mr)+'" y2="'+sy(y)+'" stroke="#f0f2f4"/>';
    out+='<text x="'+(ml-6)+'" y="'+(sy(y)+3)+'" text-anchor="end" font-size="10" fill="#9aa5b1" font-family="monospace">'+y+'</text>';
  }
  for(var g=0;g<=maxgw;g+=4){
    out+='<text x="'+sx(g)+'" y="'+(H-mb+15)+'" text-anchor="middle" font-size="10" fill="#9aa5b1" font-family="monospace">'+g+'</text>';
  }
  prog.series.forEach(function(s,idx){
    var col=TEAM_COLORS[idx%TEAM_COLORS.length];
    var pts=[], dots="";
    s.pts.forEach(function(p,g){
      if(p==null) return;
      pts.push(sx(g)+','+sy(p));
      dots+='<circle cx="'+sx(g)+'" cy="'+sy(p)+'" r="2.2" fill="'+col+'"><title>'+esc(s.cn)+' · 第'+g+'场 · '+p+'分</title></circle>';
    });
    out+='<polyline fill="none" stroke="'+col+'" stroke-width="1.9" points="'+pts.join(" ")+'"/>'+dots;
  });
  out+='<text x="'+(W-mr)+'" y="'+(H-4)+'" text-anchor="end" font-size="10" fill="#74808c">已赛场次 →</text>';
  out+='</svg>';
  return out;
}
function renderCharts(){
  $("chart-scatter").innerHTML = svgScatter(D.charts.scatter);
  $("chart-progression").innerHTML = svgProgression(D.charts.progression);
  $("legend-prog").innerHTML = D.charts.progression.series.map(function(s,i){
    return '<span><i style="background:'+TEAM_COLORS[i%TEAM_COLORS.length]+'"></i>'+esc(s.cn)+'</span>';
  }).join("");
  // strength bars
  var tb = D.table.slice().sort(function(a,b){ return a.rank-b.rank; });
  var maxA = Math.max.apply(null, tb.map(function(t){ return t.attack; }));
  var maxD = Math.max.apply(null, tb.map(function(t){ return t.defense; }));
  var hh = '<div class="str-head"><span>球队</span><span>进攻强度</span><span>防守强度</span></div>';
  tb.forEach(function(t){
    var a = Math.min(100, t.attack/1.6*100), d = Math.min(100, t.defense/1.6*100);
    hh += '<div class="str-row" title="'+esc(t.cn)+' · 进攻 '+t.attack.toFixed(2)+' · 防守 '+t.defense.toFixed(2)+'">'+
      '<span class="tn">'+esc(t.cn)+'</span>'+
      '<div class="strt"><i style="left:0;width:'+a+'%;background:#0e9f6e"></i></div>'+
      '<div class="strt"><i style="left:0;width:'+d+'%;background:#37003c"></i></div></div>';
  });
  $("chart-strength").innerHTML = hh;
  // goals by week
  var gw = D.charts.goals_by_week;
  var W=620,H=240,ml=30,mr=10,mt=12,mb=30;
  var maxg=Math.max.apply(null, gw.map(function(x){return x.goals;})) || 30;
  var bw=(W-ml-mr)/gw.length;
  var out='<svg class="chart-svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="每周总进球">';
  for(var y=0;y<=maxg;y+=Math.ceil(maxg/4/5)*5){
    var yy=H-mb-(y/maxg)*(H-mt-mb);
    out+='<line x1="'+ml+'" y1="'+yy+'" x2="'+(W-mr)+'" y2="'+yy+'" stroke="#f0f2f4"/>';
    out+='<text x="'+(ml-5)+'" y="'+(yy+3)+'" text-anchor="end" font-size="10" fill="#9aa5b1" font-family="monospace">'+y+'</text>';
  }
  gw.forEach(function(g,i){
    var bh=(g.goals/maxg)*(H-mt-mb);
    var x=ml+i*bw+bw*0.18, bwid=bw*0.64;
    out+='<g><title>'+g.date+' 当周总进球 '+g.goals+'</title><rect x="'+x+'" y="'+(H-mb-bh)+'" width="'+bwid+'" height="'+bh+'" rx="1.5" fill="#37003c" fill-opacity=".78"/></g>';
    if(i%3===0){ out+='<text x="'+(x+bwid/2)+'" y="'+(H-mb+14)+'" text-anchor="middle" font-size="9.5" fill="#9aa5b1" font-family="monospace">'+g.date+'</text>'; }
  });
  out+='</svg>';
  $("chart-goals-week").innerHTML = out;
}

/* ---------- title race ---------- */
function renderTitle(){
  var sim = D.title_sim;
  var top = sim.slice(0,10);
  var maxp = top[0].p_title || 1;
  var html = top.map(function(t,i){
    return '<div class="mini-row" style="grid-template-columns:22px 120px 1fr 60px 80px;padding:8px 0;border-bottom:1px solid #f3f4f6">'+
      '<span class="rk">'+(i+1)+'</span>'+
      '<div class="nm"><b>'+esc(t.cn)+'</b><small>'+t.pts+'分 · 预计 '+t.exp_points+'</small></div>'+
      '<div class="track" style="height:8px"><i style="width:'+Math.max(1.5,t.p_title/maxp*100)+'%"></i></div>'+
      '<span class="pct" style="min-width:52px">'+pct(t.p_title)+'</span>'+
      '<span class="num small muted" style="text-align:right">赔率 '+odds(t.fair_title)+'</span></div>';
  }).join("");
  $("chart-title").innerHTML = html;
  var rows = sim.map(function(t,i){
    return '<tr'+(i<4?' class="zone-ucl"':'')+'>'+
      '<td><span class="rk">'+(i+1)+'</span></td>'+
      '<td class="team-cell"><b>'+esc(t.cn)+'</b><small>'+esc(t.full)+'</small></td>'+
      '<td class="num">'+t.rank+'</td>'+
      '<td class="num">'+t.pts+'</td>'+
      '<td class="num">'+t.exp_points+'</td>'+
      '<td class="num">'+t.exp_rank+'</td>'+
      '<td><span class="pbar"><i style="width:'+Math.max(1,t.p_title*100)+'%"></i></span><b class="num">'+pct(t.p_title)+'</b></td>'+
      '<td class="num">'+odds(t.fair_title)+'</td>'+
      '<td><span class="pbar green"><i style="width:'+Math.max(1,t.p_top4*100)+'%"></i></span><b class="num">'+pct(t.p_top4)+'</b></td>'+
      '<td class="num">'+odds(t.fair_top4)+'</td>'+
      '<td class="num">'+pct(t.p_top5)+'</td>'+
      '<td><span class="pbar red"><i style="width:'+Math.max(1,t.p_releg*100)+'%"></i></span><b class="num">'+pct(t.p_releg)+'</b></td>'+
      '<td class="num">'+odds(t.fair_releg)+'</td>'+
    '</tr>';
  }).join("");
  $("table-title").innerHTML = '<table class="data"><thead><tr>'+
    '<th>#</th><th>球队</th><th>当前名次</th><th>当前积分</th><th>预期积分</th><th>预期名次</th>'+
    '<th>夺冠概率</th><th>夺冠赔率</th><th>前四概率</th><th>前四赔率</th><th>前五概率</th><th>降级概率</th><th>降级赔率</th>'+
    '</tr></thead><tbody>'+rows+'</tbody></table>';
}

/* ---------- awards ---------- */
function renderAwards(){
  function playerTable(list, statKey, statLabel){
    var maxp = Math.max.apply(null, list.map(function(p){ return p.p_win; })) || 1;
    var rows = list.map(function(p,i){
      var pos = POS_CN[p.pos] || p.pos || "";
      var extra = statKey === "goals" ? (p.shots ? "射门 "+p.shots : "") : ("进球 "+p.goals);
      return '<tr'+(i===0?' class="first"':'')+'>'+
        '<td class="num">'+(i+1)+'</td>'+
        '<td class="pname"><b>'+esc(p.name)+'</b><small>'+esc(p.team_cn)+' · '+esc(pos)+' · '+p.matches+'场</small></td>'+
        '<td class="num">'+p[statKey]+'</td>'+
        '<td class="num">'+p.proj_total.toFixed(1)+'</td>'+
        '<td><span class="pbar"><i style="width:'+Math.max(1.5,p.p_win/maxp*100)+'%"></i></span><b class="num">'+pct(p.p_win)+'</b></td>'+
        '<td class="odds">'+odds(p.fair_odds)+'</td>'+
      '</tr>';
    }).join("");
    return '<table class="pl-table"><thead><tr><th>#</th><th>球员</th><th>当前'+statLabel+'</th><th>预测终值</th><th>获奖概率</th><th>公平赔率</th></tr></thead><tbody>'+rows+'</tbody></table>';
  }
  $("table-gb").innerHTML = playerTable(D.players.golden_boot, "goals", "进球");
  $("table-assist").innerHTML = playerTable(D.players.assists, "assists", "助攻");
}

/* ---------- model & backtest ---------- */
function renderModel(){
  var b = D.backtest, o = D.overview, m = D.meta;
  $("model-note").innerHTML = "权重验证 LogLoss " + m.validation_logloss + "<br>生成时间 " + m.generated_cst;
  $("pipeline").innerHTML =
    '<div class="pipe"><small>STEP 01 · DATA</small><b>多源数据</b><p>近 5 个完整赛季 + 本季 155 场赛果与 xG，叠加实时市场赔率与球员榜单。</p></div>'+
    '<div class="pipe"><small>STEP 02 · RATING</small><b>Elo 评分</b><p>逐场更新球队实力分，计入主场优势、净胜球幅度与赛季间回归。</p></div>'+
    '<div class="pipe"><small>STEP 03 · GOALS</small><b>泊松攻防模型</b><p>加权泊松回归拟合每队进攻/防守系数，Dixon-Coles 低比分修正，输出比分矩阵。</p></div>'+
    '<div class="pipe"><small>STEP 04 · ENSEMBLE</small><b>机器学习集成</b><p>梯度提升 + 随机森林 + ExtraTrees + 逻辑回归，特征含 Elo、近 5 场状态、进失球与休息天数。</p></div>';
  $("pipeline-note").innerHTML = "融合权重（在 2025-26 赛季网格搜索最小化 LogLoss）：Elo <b>"+(m.weights.elo*100).toFixed(0)+"%</b> · 泊松 <b>"+(m.weights.poisson*100).toFixed(0)+"%</b> · ML 集成 <b>"+(m.weights.ml*100).toFixed(0)+"%</b>。随后六大智能体（" + D.agents.roster.map(function(r){return r.name;}).join(" / ") + "）按历史表现加权形成共识。";
  $("bt-metrics").innerHTML =
    '<div class="metric hl"><small>回测准确率</small><b>'+pct(b.accuracy)+'</b><span>市场平均赔率基准 '+pct(b.market_accuracy)+'</span></div>'+
    '<div class="metric"><small>LogLoss</small><b>'+b.logloss.toFixed(3)+'</b><span>市场基准 '+(b.market_logloss==null?'—':b.market_logloss.toFixed(3))+'</span></div>'+
    '<div class="metric"><small>Brier Score</small><b>'+b.brier.toFixed(3)+'</b><span>越低越好（三分类）</span></div>'+
    '<div class="metric"><small>回测样本</small><b>'+b.n+'</b><span>2026-27 已完赛全部场次</span></div>';
  var accs = [
    ["Elo 概率", b.model_accuracy.elo, false],
    ["泊松模型", b.model_accuracy.poisson, false],
    ["ML 集成", b.model_accuracy.ml, false],
    ["融合集成", b.model_accuracy.ensemble, true],
    ["市场基准", b.market_accuracy, "market"]
  ];
  var maxa = Math.max.apply(null, accs.map(function(a){ return a[1] || 0; }));
  $("model-cmp").innerHTML = accs.map(function(a){
    var v = a[1] == null ? 0 : a[1];
    return '<div class="model-cmp'+(a[2]==="market"?' market':'')+'"><span>'+a[0]+'</span>'+
      '<div class="bar"><i style="width:'+(v/maxa*100).toFixed(1)+'%'+(a[2]?';background:#37003c':'')+'"></i></div>'+
      '<span class="v">'+pct(v)+'</span></div>';
  }).join("");
  // confusion matrix
  var cm = b.confusion;
  var ch = '<table class="conf-matrix"><thead><tr><th>实际 \\ 预测</th><th>主胜</th><th>平局</th><th>客胜</th></tr></thead><tbody>';
  ["主胜","平局","客胜"].forEach(function(nm,i){
    ch += '<tr><th>'+nm+'</th>';
    for(var j=0;j<3;j++){
      ch += '<td'+(i===j?' class="diag"':'')+'>'+cm[i][j]+'</td>';
    }
    ch += '</tr>';
  });
  ch += '</tbody></table><div class="small muted" style="margin-top:8px">模型仅会在概率最高时给出「主胜 / 客胜」判断；平局常以实际结果出现（'+cm[1][0]+' 场实际平局被预测为主胜），这是追求整体准确率与概率校准的自然结果。</div>';
  $("conf-matrix").innerHTML = ch;
  // buckets
  $("conf-buckets").innerHTML = b.buckets.map(function(k){
    return '<div class="model-cmp"><span>'+k.bucket+' <small class="muted">('+k.n+'场)</small></span>'+
      '<div class="bar"><i style="width:'+(k.acc*100).toFixed(1)+'%"></i></div><span class="v">'+pct(k.acc,0)+'</span></div>';
  }).join("")+'<div class="small muted" style="margin-top:8px">平均置信度与实际准确率基本吻合；模型整体偏保守（置信度多集中在 40%-50%）。</div>';
  // calibration chart
  var cal = b.calibration;
  var W=420,H=260,ml=36,mr=16,mt=14,mb=34;
  if(cal.length){
    var sx=function(v){ return ml+v/0.6*(W-ml-mr); };
    var sy=function(v){ return H-mb-v/0.6*(H-mt-mb); };
    var out='<svg class="chart-svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="校准曲线">';
    out+='<line x1="'+sx(0)+'" y1="'+sy(0)+'" x2="'+sx(0.6)+'" y2="'+sy(0.6)+'" stroke="#cfd5dc" stroke-dasharray="4 3"/>';
    for(var i=0;i<=3;i++){
      var vv=0.2*i;
      out+='<line x1="'+ml+'" y1="'+sy(vv)+'" x2="'+(W-mr)+'" y2="'+sy(vv)+'" stroke="#f0f2f4"/>';
      out+='<line x1="'+sx(vv)+'" y1="'+mt+'" x2="'+sx(vv)+'" y2="'+(H-mb)+'" stroke="#f0f2f4"/>';
      out+='<text x="'+(ml-5)+'" y="'+(sy(vv)+3)+'" text-anchor="end" font-size="10" fill="#9aa5b1" font-family="monospace">'+vv.toFixed(1)+'</text>';
      out+='<text x="'+sx(vv)+'" y="'+(H-mb+14)+'" text-anchor="middle" font-size="10" fill="#9aa5b1" font-family="monospace">'+vv.toFixed(1)+'</text>';
    }
    cal.forEach(function(c){
      out+='<g><title>预测 '+c.pred_mean+' vs 实际 '+c.actual+'（n='+c.n+'）</title><circle cx="'+sx(c.pred_mean)+'" cy="'+sy(c.actual)+'" r="5" fill="#37003c" fill-opacity=".85"/></g>';
    });
    out+='<text x="'+(W-mr)+'" y="'+(H-5)+'" text-anchor="end" font-size="10" fill="#74808c">预测概率 →</text>';
    out+='<text x="12" y="'+(mt+8)+'" font-size="10" fill="#74808c" transform="rotate(-90 12 '+(mt+8)+')">实际频率</text>';
    out+='</svg>';
    $("chart-calibration").innerHTML = out + '<div class="small muted" style="margin-top:6px">虚线为完美校准参考线，圆点越贴近越准确。</div>';
  } else {
    $("chart-calibration").innerHTML = '<div class="muted small">样本不足</div>';
  }
  // agents
  $("agent-board").innerHTML = D.agents.roster.map(function(r,i){
    return '<div class="mini-row" style="grid-template-columns:22px 1fr 100px 52px;padding:9px 0;border-bottom:1px solid #f3f4f6">'+
      '<span class="rk">'+(i+1)+'</span>'+
      '<div class="nm"><b><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:'+r.color+';margin-right:6px"></span>'+esc(r.name)+'</b><small style="display:block;margin-left:13px;font-size:11px;color:#74808c">'+esc(r.desc)+'</small></div>'+
      '<div><div class="track"><i style="width:'+(r.accuracy*100).toFixed(0)+'%;background:'+r.color+'"></i></div><span class="num small muted">'+pct(r.accuracy)+' · '+r.correct+'/'+r.n+'</span></div>'+
      '<span class="pct" style="text-align:right">w '+r.weight.toFixed(2)+'</span></div>';
  }).join("");
  // recent
  $("recent-list").innerHTML = b.recent.slice().reverse().map(function(r){
    var tag = r.correct ? '<span class="tag-hit">命中</span>' : '<span class="tag-miss">未中</span>';
    return '<div class="recent-row">'+
      '<span class="rd">'+r.date.slice(5)+'</span>'+
      '<span class="rm"><b>'+esc(r.home_cn)+'</b> vs <b>'+esc(r.away_cn)+'</b></span>'+
      '<span class="rscore">'+r.score+'</span>'+
      '<span class="rp hide-sm">'+LAB[r.pred_result]+' · 模型 '+pct(Math.max.apply(null,r.probs),0)+'</span>'+
      tag+'</div>';
  }).join("");
  $("foot-meta").innerHTML = "Generated " + D.meta.generated_cst + " (UTC+8)<br>Premier League 2026-27 · n=" + D.meta.sim_n;
}

/* ---------- featured match review ---------- */
function svgReviewTrajectory(fr, compact){
  var im = fr.in_match, tr = im.trajectory || [], evs = im.events || [];
  var W = compact ? 410 : 1100, H = compact ? 340 : 320;
  var ml = compact ? 32 : 44, mr = compact ? 12 : 28;
  var mt = compact ? 58 : 40, mb = compact ? 30 : 36;
  function sx(m){ return ml + m/90*(W-ml-mr); }
  function sy(v){ return H-mb - v/100*(H-mt-mb); }
  var out = '<svg class="chart-svg" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="实时胜率走势">';
  var ytick = compact ? 50 : 25;
  for(var v=0;v<=100;v+=ytick){
    out += '<line x1="'+ml+'" y1="'+sy(v)+'" x2="'+(W-mr)+'" y2="'+sy(v)+'" stroke="#f0f2f4"/>';
    out += '<text x="'+(ml-5)+'" y="'+(sy(v)+3.5)+'" text-anchor="end" font-size="'+(compact?11:10)+'" fill="#9aa5b1" font-family="monospace">'+v+'%</text>';
  }
  var xtick = compact ? 30 : 15;
  for(var m=0;m<=90;m+=xtick){
    out += '<line x1="'+sx(m)+'" y1="'+mt+'" x2="'+sx(m)+'" y2="'+(H-mb)+'" stroke="#f5f6f8"/>';
    out += '<text x="'+sx(m)+'" y="'+(H-mb+14)+'" text-anchor="middle" font-size="'+(compact?11.5:10)+'" fill="#9aa5b1" font-family="monospace">'+m+"'"+'</text>';
  }
  out += '<line x1="'+sx(45)+'" y1="'+mt+'" x2="'+sx(45)+'" y2="'+(H-mb)+'" stroke="#cfd5dc" stroke-dasharray="4 4"/>';
  out += '<text x="'+(sx(45)+(compact?4:5))+'" y="'+(compact?H-mb-5:mt+11)+'" font-size="9" fill="#b8c0c9" font-family="monospace">HT</text>';
  if(tr.length){
    var ap = "M"+sx(tr[0].m).toFixed(1)+","+sy(0).toFixed(1);
    tr.forEach(function(p){ ap += "L"+sx(p.m).toFixed(1)+","+sy(p.h).toFixed(1); });
    ap += "L"+sx(tr[tr.length-1].m).toFixed(1)+","+sy(0).toFixed(1)+"Z";
    out += '<path d="'+ap+'" fill="#37003c" fill-opacity=".06"/>';
  }
  function stepLine(key, color, dash, w){
    var d = "";
    tr.forEach(function(p, i){
      var x = sx(p.m).toFixed(1), y = sy(p[key]).toFixed(1);
      if(i === 0){ d += "M"+x+","+y; }
      else { d += "L"+x+","+sy(tr[i-1][key]).toFixed(1)+"L"+x+","+y; }
    });
    return '<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+w+'"'+(dash?' stroke-dasharray="'+dash+'"':'')+' stroke-linejoin="round"/>';
  }
  out += stepLine("a", "#0e9f6e", null, compact ? 1.6 : 1.5);
  out += stepLine("d", "#9aa5b1", compact ? "4 3" : "5 4", 1.4);
  out += stepLine("h", "#37003c", null, compact ? 2.4 : 2.2);
  if(tr.length){
    var last = tr[tr.length-1];
    out += '<circle cx="'+sx(last.m)+'" cy="'+sy(last.h)+'" r="'+(compact?4:3.5)+'" fill="#37003c"/>';
    out += '<circle cx="'+sx(last.m)+'" cy="'+sy(last.d)+'" r="2.8" fill="#9aa5b1"/>';
    out += '<circle cx="'+sx(last.m)+'" cy="'+sy(last.a)+'" r="2.8" fill="#0e9f6e"/>';
  }
  evs.forEach(function(ev){
    var x = sx(ev.minute), col = ev.team === "home" ? "#37003c" : "#0e9f6e";
    var many = ev.minute > 78;
    var lx = many ? x-(compact?4:6) : x+(compact?4:6), anchor = many ? "end" : "start";
    var sgn = (ev.swing_home_pp >= 0 ? "+" : "") + ev.swing_home_pp.toFixed(1);
    out += '<g><title>'+esc(ev.label)+' '+esc(ev.player)+' · 比分 '+ev.score[0]+'-'+ev.score[1]+' · 主胜 '+sgn+'pp</title>';
    out += '<line x1="'+x+'" y1="'+mt+'" x2="'+x+'" y2="'+(H-mb)+'" stroke="'+col+'" stroke-opacity=".28" stroke-dasharray="3 3"/>';
    out += '<circle cx="'+x+'" cy="'+sy(ev.p_before[0])+'" r="'+(compact?3.5:3)+'" fill="#fff" stroke="'+col+'" stroke-width="1.5"/>';
    out += '<circle cx="'+x+'" cy="'+sy(ev.p_after[0])+'" r="'+(compact?5:4.5)+'" fill="'+col+'"/>';
    if(compact){
      out += '<text x="'+lx+'" y="'+(mt-30)+'" text-anchor="'+anchor+'" font-size="11.5" font-weight="700" fill="'+col+'" font-family="monospace">'+esc(ev.label)+' '+ev.score[0]+'-'+ev.score[1]+'</text>';
      out += '<text x="'+lx+'" y="'+(mt-16)+'" text-anchor="'+anchor+'" font-size="11" fill="#74808c" font-family="monospace">'+sgn+'pp</text>';
    } else {
      out += '<text x="'+lx+'" y="'+(mt+11)+'" text-anchor="'+anchor+'" font-size="10.5" font-weight="700" fill="'+col+'" font-family="monospace">'+esc(ev.label)+' '+ev.score[0]+'-'+ev.score[1]+'</text>';
      out += '<text x="'+lx+'" y="'+(mt+23)+'" text-anchor="'+anchor+'" font-size="10" fill="#74808c" font-family="monospace">主胜 '+sgn+'pp</text>';
    }
    out += '</g>';
  });
  if(!compact){
    out += '<text x="'+ml+'" y="'+(mt-16)+'" font-size="10" fill="#74808c">实时胜率</text>';
    out += '<text x="'+(W-mr)+'" y="'+(H-6)+'" text-anchor="end" font-size="10" fill="#74808c">比赛分钟 →</text>';
  }
  out += '</svg>';
  return out;
}

function renderReview(){
  var fr = D.featured_review;
  if(!fr){
    $("review-note").textContent = "暂无复盘数据";
    $("review-body").innerHTML = '<div class="panel muted small">本期暂无重点比赛复盘数据。</div>';
    return;
  }
  var sc = fr.score, md = fr.model, h = fr.hit, od = fr.odds, im = fr.in_match;
  $("review-note").textContent = fr.date + (fr.venue ? " · " + fr.venue : "");

  var checks = h.checks || [];
  var tags = checks.map(function(c){
    return '<span class="rv-tag'+(c.hit?'':' miss')+'">'+(c.hit?'✓ ':'✗ ')+esc(c.name)+(c.hit?' 命中':' 未中')+'</span>';
  }).join("");
  tags += h.score_hit
    ? '<span class="rv-tag">比分 '+h.pred_score.join("-")+' 命中</span>'
    : '<span class="rv-tag warn">比分预测 '+h.pred_score.join("-")+' · 未中</span>';

  var hero = '<div class="panel" style="margin-bottom:18px"><div class="rv-hero">'+
    '<div>'+
      '<div class="rv-date">'+esc(fr.date)+(fr.venue?' · '+esc(fr.venue):'')+' · 英超 2026-27</div>'+
      '<div class="rv-score">'+
        '<div class="rv-team"><b>'+esc(fr.home_cn)+'</b><small>'+esc(fr.home_full)+'</small></div>'+
        '<div class="rv-num">'+sc[0]+'<small>:</small>'+sc[1]+'</div>'+
        '<div class="rv-team a"><b>'+esc(fr.away_cn)+'</b><small>'+esc(fr.away_full)+'</small></div>'+
      '</div>'+
      '<div class="rv-tags">'+tags+'</div>'+
    '</div>'+
    '<div>'+
      '<div class="rv-sub" style="margin-top:0">复盘要点</div>'+
      '<ul class="rv-points">'+fr.key_points.map(function(k){ return '<li>'+esc(k)+'</li>'; }).join("")+'</ul>'+
    '</div>'+
  '</div></div>';

  // 01 赛前赔率
  var oddsRows = od.outcomes.map(function(o){
    var driftCls = o.drift_pp > 0.05 ? " up" : (o.drift_pp < -0.05 ? " dn" : "");
    var driftTxt = (o.drift_pp >= 0 ? "+" : "") + o.drift_pp.toFixed(1) + "pp";
    var amO = (o.open_american > 0 ? "+" : "") + o.open_american;
    var amC = (o.close_american > 0 ? "+" : "") + o.close_american;
    return '<tr>'+
      '<td class="rl">'+esc(o.label)+'</td>'+
      '<td>'+odds(o.open_decimal)+'<span class="am">'+amO+'</span></td>'+
      '<td>'+odds(o.close_decimal)+'<span class="am">'+amC+'</span></td>'+
      '<td><div class="rv-dual">'+
        '<div class="drow"><span>市场</span><div class="dbar"><i class="mk" style="width:'+Math.min(100,o.close_devig/60*100).toFixed(1)+'%"></i></div><span>'+o.close_devig.toFixed(1)+'%</span></div>'+
        '<div class="drow"><span>模型</span><div class="dbar"><i class="md" style="width:'+Math.min(100,o.model_prob/60*100).toFixed(1)+'%"></i></div><span>'+o.model_prob.toFixed(1)+'%</span></div>'+
      '</div></td>'+
      '<td class="drift'+driftCls+'">'+driftTxt+'</td>'+
    '</tr>';
  }).join("");
  var gapTxt = od.outcomes.map(function(o){
    return esc(o.label)+' '+(o.model_gap_pp >= 0 ? "+" : "") + o.model_gap_pp.toFixed(1) + "pp";
  }).join(" · ");

  var sp = od.spread, tt = od.total;
  var margin = sc[0] - sc[1];
  var hcRes = margin + sp.close.line;
  var hcTxt = hcRes > 0 ? "主队让球赢盘" : (hcRes < 0 ? "主队让球输盘" : "让球走盘");
  var hcLineTxt = sp.close.line < 0 ? esc(fr.home_cn) + " " + sp.close.line : esc(fr.home_cn) + " +" + sp.close.line;
  var totGoals = sc[0] + sc[1];
  var openRes = totGoals > tt.open.line ? "大球" : "小球";
  var closeRes = totGoals > tt.close.line ? "大球" : "小球";
  var linesHtml = '<div class="rv-lines">'+
    '<div class="rv-line">'+
      '<div class="lt"><b>让球 · '+hcLineTxt+'</b><span>主队 '+sp.open.home_decimal.toFixed(2)+' → '+sp.close.home_decimal.toFixed(2)+'</span></div>'+
      '<p>收盘：'+esc(fr.home_cn)+' '+sp.close.line+' 赔率 '+sp.close.home_decimal.toFixed(2)+'（'+(sp.close.home_american>0?'+':'')+sp.close.home_american+'） · '+esc(fr.away_cn)+' +'+Math.abs(sp.close.line)+' 赔率 '+sp.close.away_decimal.toFixed(2)+'。实际 '+esc(fr.home_cn)+'净胜 '+margin+' 球，'+hcTxt+'。</p>'+
    '</div>'+
    '<div class="rv-line">'+
      '<div class="lt"><b>大小球 · '+tt.open.line+' → '+tt.close.line+'</b><span>收盘 大 '+tt.close.over_decimal.toFixed(2)+' / 小 '+tt.close.under_decimal.toFixed(2)+'</span></div>'+
      '<p>开盘 '+tt.open.line+'（大 '+tt.open.over_decimal.toFixed(2)+' / 小 '+tt.open.under_decimal.toFixed(2)+'）→ 收盘 '+tt.close.line+'（大 '+tt.close.over_decimal.toFixed(2)+' / 小 '+tt.close.under_decimal.toFixed(2)+'）。实际总进球 '+totGoals+' 球：按开盘 '+tt.open.line+' 属'+openRes+'，按收盘 '+tt.close.line+' 属'+closeRes+'。</p>'+
    '</div>'+
  '</div>';

  var oddsPanel = '<div class="panel">'+
    '<div class="panel-h"><b>赛前赔率 · 开盘 → 收盘</b><small>'+esc(od.provider||"市场")+' · 小数 / 美式</small></div>'+
    '<div class="rv-sub">胜平负（1X2）</div>'+
    '<div style="overflow-x:auto"><table class="rv-tbl">'+
      '<thead><tr><th>选项</th><th>开盘</th><th>收盘</th><th>去水概率：市场收盘 vs 模型</th><th>变动</th></tr></thead>'+
      '<tbody>'+oddsRows+'</tbody></table></div>'+
    '<div class="small muted" style="margin-top:8px">模型 − 市场收盘去水概率：'+gapTxt+'</div>'+
    '<div class="rv-sub">关键盘口</div>'+linesHtml+
  '</div>';

  // 02 命中情况
  var badgeCls = h.model_hit ? "" : " miss";
  var hitHead = '<div class="rv-hit-head">'+
    '<div class="rv-hit-col"><small>模型预测</small><b>'+esc(h.model_pred_zh)+' · '+h.pred_score.join("-")+'</b><span>概率 '+h.model_prob.toFixed(1)+'%</span></div>'+
    '<div class="rv-hit-badge'+badgeCls+'"><i>'+(h.model_hit?'✓':'✗')+'</i>'+(h.model_hit?'胜负命中':'未中')+'</div>'+
    '<div class="rv-hit-col actual"><small>实际结果</small><b>'+esc(h.actual_result_zh)+' · '+h.actual_score.join("-")+'</b><span>比分'+(h.score_hit?'命中':'未中')+'</span></div>'+
  '</div>';
  var meta = '<div class="rv-meta">'+
    '<div><span>赛果发生概率 · 模型</span><b>'+h.model_prob_actual.toFixed(1)+'%</b></div>'+
    '<div><span>赛果发生概率 · 市场收盘</span><b>'+h.market_prob_actual.toFixed(1)+'%</b></div>'+
    '<div><span>模型 − 市场（主胜）</span><b>'+(h.edge_pp>=0?'+':'')+h.edge_pp.toFixed(1)+'pp</b></div>'+
    '<div><span>预期进球 λ</span><b>'+md.exp_goals[0].toFixed(2)+' : '+md.exp_goals[1].toFixed(2)+'</b></div>'+
    '<div><span>最可能比分</span><b>'+md.pred_score.join("-")+' → 实际 '+h.actual_score.join("-")+'</b></div>'+
    '<div class="wide"><span>组件主胜概率</span><b>Elo '+md.components.elo[0].toFixed(1)+' · 泊松 '+md.components.poisson[0].toFixed(1)+' · ML '+md.components.ml[0].toFixed(1)+'</b></div>'+
  '</div>';
  var checksHtml = '<div class="rv-checks">'+checks.map(function(c){
    return '<div class="rv-check '+(c.hit?'ok':'no')+'">'+
      '<span class="nm">'+esc(c.name)+'</span>'+
      '<span class="pk">'+esc(c.pick)+' → '+esc(c.actual)+'</span>'+
      '<span class="st">'+(c.hit?'命中':'未中')+'</span></div>';
  }).join("")+'</div>';
  var hitPanel = '<div class="panel">'+
    '<div class="panel-h"><b>命中情况</b><small>模型预测 vs 实际结果</small></div>'+
    hitHead+meta+checksHtml+
  '</div>';

  // 03 赛中进程
  var facts = [
    ["半场", im.half_score.join("-")],
    ["半场主胜概率", im.halftime_probs[0].toFixed(1)+"%"],
    ["领先", im.lead_minutes+" 分钟"],
    ["平局", im.tied_minutes+" 分钟"],
    ["落后", im.trail_minutes+" 分钟"],
    ["平均主胜概率", im.avg_home_prob.toFixed(1)+"%"]
  ].map(function(f){ return '<span class="rv-fact">'+f[0]+'<b>'+f[1]+'</b></span>'; }).join("");
  var evHtml = im.events.map(function(ev){
    var up = ev.swing_home_pp >= 0;
    var sgn = (up?"+":"") + ev.swing_home_pp.toFixed(1) + "pp";
    var tt2 = '<span class="tt '+(ev.team==="home"?"h":"a")+'">'+esc(ev.team==="home"?fr.home_cn:fr.away_cn)+'</span>';
    return '<div class="rv-ev">'+
      '<span class="mn">'+esc(ev.label)+'</span>'+
      '<span class="who"><b>'+esc(ev.player)+'</b>'+(ev.header?' <span class="muted">头球</span>':'')+(ev.assist?'<small>助攻 '+esc(ev.assist)+'</small>':'')+tt2+'</span>'+
      '<span class="sc">'+ev.score[0]+'-'+ev.score[1]+'</span>'+
      '<span class="sw '+(up?'up':'dn')+'">'+sgn+'</span>'+
      '<span class="pp">主胜 '+ev.p_before[0].toFixed(1)+'% → '+ev.p_after[0].toFixed(1)+'%</span>'+
    '</div>';
  }).join("");
  var chartPanel = '<div class="panel" style="margin-bottom:18px">'+
    '<div class="panel-h"><b>赛中进程 · 实时胜率</b><small>赛前模型 λ 随比分与时间滚动计算</small></div>'+
    '<div class="rv-chart-desk">'+svgReviewTrajectory(fr, false)+'</div>'+
    '<div class="rv-chart-mob">'+svgReviewTrajectory(fr, true)+'</div>'+
    '<div class="legend">'+
      '<span><i style="background:#37003c"></i>'+esc(fr.home_cn)+'胜</span>'+
      '<span><i style="background:#9aa5b1"></i>平局</span>'+
      '<span><i style="background:#0e9f6e"></i>'+esc(fr.away_cn)+'胜</span>'+
      '<span><i style="background:#37003c;opacity:.35"></i>进球事件</span>'+
    '</div>'+
    '<div class="rv-chart-note">实时胜率由赛前模型的预期进球 λ '+md.exp_goals[0].toFixed(2)+' : '+md.exp_goals[1].toFixed(2)+' 按剩余时间泊松重现计算，用以检验比赛进程与赔率逻辑的一致性，并非真实滚球盘赔率；圆点标记进球瞬间主胜概率的跳变。</div>'+
    '<div class="rv-facts">'+facts+'</div>'+
    '<div class="rv-events">'+evHtml+'</div>'+
  '</div>';

  // 04 关键数据与影响程度
  var fmtStat = function(r, v){
    if(r.key === "pass_pct" || r.key === "possession") return v.toFixed(1);
    return Math.abs(v - Math.round(v)) < 0.005 ? String(v) : v.toFixed(2);
  };
  var statHtml = '<div class="rv-stat-head"><span>'+esc(fr.home_cn)+'</span><span></span><span>指标</span><span></span><span>'+esc(fr.away_cn)+'</span></div>'+
    (fr.stat_rows || []).map(function(r){
      var mx = Math.max(r.home, r.away) || 1;
      return '<div class="rv-stat-row">'+
        '<span class="vl">'+fmtStat(r, r.home)+'</span>'+
        '<div class="rv-bp h"><i style="width:'+(r.home/mx*100).toFixed(1)+'%"></i></div>'+
        '<span class="sl">'+esc(r.label)+'</span>'+
        '<div class="rv-bp a"><i style="width:'+(r.away/mx*100).toFixed(1)+'%"></i></div>'+
        '<span class="vr">'+fmtStat(r, r.away)+'</span>'+
      '</div>';
    }).join("");
  var xo = fr.xg_outcome;
  var xgHtml = '<div class="rv-xg">'+
    '<div class="xt">按实际 xG 折算的赛果概率</div>'+
    probBarHTML({H: xo.probs[0]/100, D: xo.probs[1]/100, A: xo.probs[2]/100})+
    '<p>预期进球 xG <b>'+fr.team_stats.home.xg.toFixed(2)+' : '+fr.team_stats.away.xg.toFixed(2)+'</b>，按此折算 '+esc(fr.home_cn)+' 主胜 '+xo.probs[0].toFixed(1)+'%，低于赛前模型的 '+md.probs[0].toFixed(1)+'%——比赛过程只是小优。转化：'+esc(fr.home_cn)+' 实际进球 − xG = <b>'+(xo.home_goals_minus_xg>=0?'+':'')+xo.home_goals_minus_xg.toFixed(2)+'</b>，'+esc(fr.away_cn)+' = <b>'+(xo.away_goals_minus_xg>=0?'+':'')+xo.away_goals_minus_xg.toFixed(2)+'</b>。</p>'+
  '</div>';
  var imps = fr.impacts || [];
  var maxImp = imps.reduce(function(a, b){ return Math.max(a, Math.abs(b.impact_pp)); }, 1);
  var impHtml = imps.map(function(it){
    var up = it.impact_pp >= 0;
    return '<div class="rv-imp">'+
      '<div class="rv-imp-top"><span><span class="k">'+esc(it.kind)+'</span><span class="f">'+esc(it.factor)+'</span></span>'+
      '<span class="val '+(up?'up':'dn')+'">'+(up?'+':'')+it.impact_pp.toFixed(1)+'pp</span></div>'+
      '<div class="d">'+esc(it.detail)+'</div>'+
      '<div class="track"><i class="'+(up?'up':'dn')+'" style="width:'+(Math.abs(it.impact_pp)/maxImp*100).toFixed(1)+'%"></i></div>'+
    '</div>';
  }).join("");
  var impactPanel = '<div class="panel">'+
    '<div class="panel-h"><b>关键数据与影响程度</b><small>对主胜结果的实际影响（百分点）</small></div>'+
    '<div class="rv-impact-grid">'+
      '<div>'+
        '<div class="rv-sub" style="margin-top:0">全场技术统计 · '+esc(fr.home_cn)+' vs '+esc(fr.away_cn)+'</div>'+
        statHtml+xgHtml+
      '</div>'+
      '<div>'+
        '<div class="rv-sub" style="margin-top:0">结果影响因素排序</div>'+
        impHtml+
        '<div class="small muted" style="margin-top:4px;line-height:1.55">赛中事件 = 进球瞬间主胜实时胜率跳变；过程数据 = 按实际 xG 折算的主胜概率相对赛前模型的差；赛前因素 = 模型相对联赛主场均值的溢价。</div>'+
      '</div>'+
    '</div>'+
  '</div>';

  // 05 教练战术复盘
  var coachPanel = "";
  var cr = fr.coach_review;
  if(cr && cr.by_team){
    var crForm = '<div class="cr-form">'+
      '<div class="cr-fside"><small>'+esc(fr.home_cn)+' · 阵型</small><b>'+(cr.formations.home ? esc(cr.formations.home) : "—")+'</b></div>'+
      '<span class="cr-vs">VS</span>'+
      '<div class="cr-fside a"><small>'+esc(fr.away_cn)+' · 阵型</small><b>'+(cr.formations.away ? esc(cr.formations.away) : "—")+'</b></div>'+
    '</div>';

    var crCard = function(side, teamCn){
      var t = cr.by_team[side];
      if(!t) return "";
      var vcls = t.verdict_cls === "good" ? "" : (" " + t.verdict_cls);
      var subsHtml = (t.subs || []).map(function(s){
        var stCls = s.state === "领先" ? " lead" : (s.state === "落后" ? " trail" : "");
        var up = s.delta_15_pp >= 0;
        var efTxt = s.window_end > s.minute
          ? '换人后至第 '+s.window_end+"' 分钟 · 本队胜率 "+s.p_team_at.toFixed(1)+'% → '+s.p_team_15.toFixed(1)+'% <i class="'+(up?'up':'dn')+'">'+(up?'+':'')+s.delta_15_pp.toFixed(1)+'pp</i>'
          : '补时登场 · 终场前本队胜率 '+s.p_team_at.toFixed(1)+'%';
        return '<div class="cr-sub">'+
          '<span class="mn">'+esc(s.label)+'</span>'+
          '<div class="sw"><b class="in">↑ '+esc(s.in)+'</b><span class="ar">替下</span><b class="out">↓ '+esc(s.out)+'</b></div>'+
          '<span class="st'+stCls+'">'+esc(s.state_cn)+'</span>'+
          '<span class="ef">'+efTxt+'</span>'+
        '</div>';
      }).join("");
      if(!subsHtml) subsHtml = '<div class="small muted">本场未做换人。</div>';
      var notesHtml = (t.notes || []).map(function(n){ return '<li>'+esc(n)+'</li>'; }).join("");
      var playersHtml = (t.standouts || []).map(function(p){
        var tags = (p.tags || []).map(function(tg){
          return '<span class="cr-chip'+(tg.cls ? ' '+tg.cls : '')+'">'+esc(tg.label)+'</span>';
        }).join("");
        return '<div class="cr-pl">'+
          '<div class="cr-pl-top"><b>'+esc(p.name)+'</b><small>'+esc(p.pos_zh)+' · '+p.minutes+'′</small>'+tags+'</div>'+
          '<div class="cr-pl-line">'+esc(p.line)+'</div>'+
        '</div>';
      }).join("");
      var sc = t.state_counts || {};
      return '<div class="cr-card">'+
        '<div class="cr-head">'+
          '<div><b>'+esc(teamCn)+' 主帅</b><small>阵型 '+(t.formation ? esc(t.formation) : "—")+' · 换人 '+t.sub_count+' 次</small></div>'+
          '<span class="cr-verdict'+vcls+'">'+esc(t.verdict)+'</span>'+
        '</div>'+
        '<div class="cr-kpis">'+
          '<span>换人<b>'+t.sub_count+'</b></span>'+
          '<span>首次<b>'+(t.first_sub != null ? t.first_sub+"'" : "—")+'</b></span>'+
          '<span>平局时<b>'+(sc["平局"]||0)+'</b></span>'+
          '<span>领先时<b>'+(sc["领先"]||0)+'</b></span>'+
          '<span>落后时<b>'+(sc["落后"]||0)+'</b></span>'+
        '</div>'+
        '<div class="rv-sub">临场调整 · 换人时间轴</div>'+
        '<div class="cr-subs">'+subsHtml+'</div>'+
        '<div class="rv-sub">调整解读</div>'+
        '<ul class="cr-notes">'+notesHtml+'</ul>'+
        '<div class="rv-sub">球员表现 · 本队最佳</div>'+
        '<div class="cr-players">'+playersHtml+'</div>'+
      '</div>';
    };
    var crSum = (cr.summary || []).map(function(s){ return '<p>'+esc(s)+'</p>'; }).join("");
    coachPanel = '<div class="panel" style="margin-top:18px">'+
      '<div class="panel-h"><b>教练战术复盘 · 临场调整与球员表现</b><small>基于 ESPN 赛后阵容 / 换人 / 球员数据推导</small></div>'+
      crForm +
      '<div class="cr-grid">'+crCard("home", fr.home_cn)+crCard("away", fr.away_cn)+'</div>'+
      '<div class="cr-summary"><div class="rv-sub">总体解读</div>'+crSum+'</div>'+
    '</div>';
  }

  $("review-body").innerHTML = hero +
    '<div class="grid-2" style="margin-bottom:18px">'+oddsPanel+hitPanel+'</div>'+
    chartPanel + impactPanel + coachPanel;
}

renderHero();
renderPredictions();
renderReview();
renderTable();
renderCharts();
renderTitle();
renderAwards();
renderModel();
})();
</script>
</body>
</html>
"""


def generate_dashboard(data=None):
    if data is None:
        with open(os.path.join(EPL_DIR, "epl_model_output.json")) as f:
            data = json.load(f)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML.replace("__DATA__", payload)
    out_path = os.path.join(OUTPUT_DIR, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    ts = datetime.now(timezone.utc) + pd_timedelta_hours(8)
    # 同时保留一份带日期的副本，方便回溯
    dated = os.path.join(OUTPUT_DIR, f"epl_dashboard_{ts.strftime('%Y%m%d_%H%M')}.html")
    with open(dated, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"仪表盘已生成: {out_path} ({len(html)/1024:.0f} KB)")
    return out_path


def pd_timedelta_hours(h):
    from datetime import timedelta
    return timedelta(hours=h)


if __name__ == "__main__":
    generate_dashboard()
