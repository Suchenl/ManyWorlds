#!/usr/bin/env bash
# Rebuild the page's Chinese strings after editing English text in site_src/.
#   tools/refresh_zh.sh            # needs Google Chrome (CHROME=... to override)
# Builds both page variants, dumps their English keys with headless Chrome, regenerates
# site_src/assets/js/i18n_zh.js from site_src/tools/i18n_zh.py and rebuilds the public page.
set -euo pipefail
cd "$(dirname "$0")/.."
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
OUT=_build/i18n
rm -rf "$OUT" && mkdir -p "$OUT"
python3 site_src/tools/build_page.py --out site_src/dist/index.html >/dev/null
python3 tools/build_site.py >/dev/null
MANYWORLDS_ANON_PATTERNS=/dev/null python3 tools/build_site.py --anonymous --out "$OUT/anon" >/dev/null 2>&1 || true
for v in public anon; do
  f=site/index.html; [ "$v" = anon ] && f="$OUT/anon/index.html"
  "$CHROME" --headless=new --disable-gpu --virtual-time-budget=8000 \
    --dump-dom "file://$PWD/$f?i18n_dump=1&lang=en" > "$OUT/dom_$v.html" 2>/dev/null
  [ -s "$OUT/dom_$v.html" ] || { echo "empty DOM dump for $v (retry; two Chrome instances can collide)"; exit 1; }
done
python3 - "$OUT" <<'EOF'
import html, json, re, sys
out, keys = sys.argv[1], []
for v in ("public", "anon"):
    m = re.search(r'<textarea id="i18n-dump">(.*?)</textarea>', open(f"{out}/dom_{v}.html").read(), re.S)
    keys += [k for k in json.loads(html.unescape(m.group(1))) if k not in keys]
json.dump(keys, open(f"{out}/keys.json", "w"), ensure_ascii=False)
print(f"{len(keys)} English keys")
EOF
(cd site_src && python3 tools/i18n_zh.py --keys "../$OUT/keys.json" --show "${SHOW:-0}" | grep -v '^unresolved')
python3 tools/build_site.py
