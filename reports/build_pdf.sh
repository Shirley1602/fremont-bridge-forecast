#!/usr/bin/env bash
# Rebuild the PDF reports from Markdown (needs pandoc + Chrome/Chromium)
set -e; cd "$(dirname "$0")"
pandoc task1_insights.md -s --css style.css --embed-resources --resource-path=. -o /tmp/task1.html
pandoc task2_forecast.md -s --css task2.css --embed-resources --resource-path=. -o /tmp/task2.html
for n in 1 2; do out=$( [ $n = 1 ] && echo task1_insights || echo task2_forecast )
  google-chrome --headless --no-sandbox --no-pdf-header-footer --print-to-pdf=$out.pdf /tmp/task$n.html; done
