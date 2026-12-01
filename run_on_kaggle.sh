#!/bin/bash
# Run the Final-GNN2 Streamlit app inside a Kaggle notebook session and expose it with a
# Cloudflare quick tunnel. Run in a notebook cell after the export cell:
#   !curl -sL https://raw.githubusercontent.com/deekshantdahal12/final-gnn2/main/run_on_kaggle.sh | bash
W=/kaggle/working
cd $W
echo "[1/4] Getting the app code..."
rm -rf $W/final-gnn2-app && git clone -q https://github.com/deekshantdahal12/final-gnn2.git $W/final-gnn2-app
echo "[2/4] Installing Streamlit..."
pip install -q streamlit plotly > /dev/null 2>&1
META=$(find $W -maxdepth 3 -name meta.json -path "*final_gnn2_bundle*" | head -1)
if [ -z "$META" ]; then echo "ERROR: run the export cell first (final_gnn2_bundle/meta.json not found)"; exit 1; fi
export FINAL_GNN2_BUNDLE=$(dirname "$META")
export FINAL_GNN2_DB=$W/accounts.db
pkill -f "streamlit run" > /dev/null 2>&1; pkill -f "cloudflared tunnel" > /dev/null 2>&1
echo "[3/4] Starting Streamlit (model bundle: $FINAL_GNN2_BUNDLE)..."
cd $W/final-gnn2-app
nohup streamlit run streamlit_app.py --server.port 8501 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false \
  --browser.gatherUsageStats false > $W/streamlit.log 2>&1 &
echo "[4/4] Opening a public tunnel..."
[ -x $W/cloudflared ] || { wget -q -O $W/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x $W/cloudflared; }
nohup $W/cloudflared tunnel --url http://localhost:8501 --no-autoupdate > $W/cloudflared.log 2>&1 &
URL=""
for i in $(seq 1 60); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' $W/cloudflared.log | head -1)
  [ -n "$URL" ] && break
  sleep 2
done
for i in $(seq 1 30); do curl -s localhost:8501/_stcore/health | grep -q ok && break; sleep 2; done
if [ -n "$URL" ]; then
  echo ""
  echo "=============================================================="
  echo " Final-GNN2 app is running:  $URL"
  echo " (works while this Kaggle session is running)"
  echo "=============================================================="
else
  echo "Tunnel did not start. Last log lines:"; tail -5 $W/cloudflared.log
fi
