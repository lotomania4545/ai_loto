#!/usr/bin/env bash
set -euo pipefail
branch=refs/heads/evo-state
state=$(mktemp -d)
export EVO_DB="$state/evo-loto.sqlite3"
export GIT_INDEX_FILE="$state/index"
git read-tree --empty
parent=
if git ls-remote --exit-code --heads origin "$branch" >/dev/null; then
  git fetch --no-tags origin "$branch"
  parent=$(git rev-parse FETCH_HEAD)
  git read-tree "$parent"
  git show "$parent:evo-loto.sqlite3" > "$EVO_DB"
else
  result=$?
  if [[ $result != 2 ]]; then exit "$result"; fi
fi
cli=(python -m src.evo_loto.cli)
extra=()
if [[ ${DRY_RUN:-false} == true ]]; then extra+=(--dry-run); fi
case "$EVO_ACTION" in
  data) "${cli[@]}" data update || operation_status=$? ;;
  research|resume|evolve)
    group=research; operation=run
    if [[ $EVO_ACTION == evolve ]]; then group=evolve; fi
    if [[ $EVO_ACTION == resume ]]; then operation=resume; fi
    "${cli[@]}" "$group" "$operation" --domain "${EVO_DOMAIN:-all}" \
      --budget "${EVO_BUDGET:-24}" --minutes "${EVO_MINUTES:-5}" \
      --workers "${EVO_WORKERS:-1}" --seed "${EVO_SEED:-0}" "${extra[@]}"
    ;;
  predict)
    if [[ -z ${EVO_PREDICTION_DEADLINE:-} ]]; then
      EVO_PREDICTION_DEADLINE="$(TZ=Asia/Tokyo date +%F)T${EVO_CUTOFF:?configure EVO_CUTOFF}+09:00"
      export EVO_PREDICTION_DEADLINE
    fi
    "${cli[@]}" predict "${extra[@]}"
    ;;
  report) ;;
  doctor) "${cli[@]}" system doctor ;;
  *) exit 2 ;;
esac
if [[ ${operation_status:-0} -gt 1 ]]; then exit "$operation_status"; fi
if [[ ${DRY_RUN:-false} == true ]]; then exit 0; fi
"${cli[@]}" report weekly --output "$state/REPORT.md"
if [[ $(wc -c < "$EVO_DB") -ge 67108864 ]]; then exit 2; fi
for file in evo-loto.sqlite3 REPORT.md; do
  blob=$(git hash-object -w "$state/$file")
  git update-index --add --cacheinfo "100644,$blob,$file"
done
tree=$(git write-tree)
parents=()
if [[ -n $parent ]]; then
  if [[ $tree == "$(git rev-parse "$parent^{tree}")" ]]; then exit 0; fi
  parents=(-p "$parent")
fi
commit=$(git -c user.name=evo-loto -c user.email=evo-loto@users.noreply.github.com \
  commit-tree "$tree" "${parents[@]}" -m "Update EVO-Loto state")
git push origin "$commit:$branch"
exit "${operation_status:-0}"
