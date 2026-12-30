#!/bin/bash
set -e
cd "$(dirname "$0")"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "===== 英超 2026-27 每日更新 ====="

ODDS_API_KEY="${ODDS_API_KEY:-99459d111ea685ab723b0385811713be}"
CLOUDFLARE_API_TOKEN="${CLOUDFLARE_API_TOKEN:-cfut_nptJdYcPeEBaP9GErjrzN1Bem7LHsU5ESF5TKRXW0c6fcc73}"

export ODDS_API_KEY
export CLOUDFLARE_API_TOKEN

# 1. 刷新数据：赛果/xG(含最新一轮 ESPN 赛果) + 实时赔率 + 球员榜单
log "获取最新数据..."
python3 epl_data.py 2>&1 || log "epl_data.py 失败"

# 2. 模型预测 + 回测 + 蒙特卡洛模拟
log "运行预测模型..."
python3 epl_engine.py 2>&1 || log "epl_engine.py 失败"

# 3. 生成仪表盘
log "生成仪表盘..."
python3 epl_visualizer.py 2>&1 || log "epl_visualizer.py 失败"

# 4. Deploy to Cloudflare Pages (project worldcup-2026 -> wc.datame.uk)
mkdir -p /tmp/wc-deploy
cp output/index.html /tmp/wc-deploy/index.html
if [ -n "$CLOUDFLARE_API_TOKEN" ]; then
  npx wrangler pages deploy /tmp/wc-deploy --project-name worldcup-2026 --branch main --commit-dirty=true 2>&1
else
  log "CLOUDFLARE_API_TOKEN 未设置，跳过部署"
fi

# 5. Commit and push to GitHub
git add -A 2>/dev/null
git commit -m "daily update $(date '+%Y-%m-%d %H:%M')" 2>/dev/null || log "无变更需要提交"
git push origin main 2>&1 || log "Git push 失败"

log "===== 每日更新完成: $(date '+%Y-%m-%d %H:%M') ====="
