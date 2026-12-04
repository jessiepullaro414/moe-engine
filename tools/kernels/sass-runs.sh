#!/bin/bash
# Runs of memory, FMA, shuffle and branch instructions in a SASS file, to see whether loads are issued together.
#   bash sass-runs.sh FILE [lines]
grep -E 'LDG|FFMA|BRA|SHFL|BAR|STG|EXIT|MUFU' "$1" | sed -E 's#^ */\*[0-9a-f]+\*/ +##; s#^@!?P[0-9T] +##; s# .*##' | uniq -c | head -${2:-80}
