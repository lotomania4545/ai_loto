#!/usr/bin/env bash
set -euo pipefail
branch=refs/heads/evo-state
state=$(mktemp -d)
trap 'rm -rf -- "$state"' EXIT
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
persist_state() {
  "${cli[@]}" report weekly --output "$state/REPORT.md"
  if [[ $(wc -c < "$EVO_DB") -ge 67108864 ]]; then exit 2; fi
  for file in evo-loto.sqlite3 REPORT.md; do
    blob=$(git hash-object -w "$state/$file")
    git update-index --add --cacheinfo "100644,$blob,$file"
  done
  tree=$(git write-tree)
  parents=()
  if [[ -n $parent ]]; then
    if [[ $tree == "$(git rev-parse "$parent^{tree}")" ]]; then return 0; fi
    parents=(-p "$parent")
  fi
  commit=$(git -c user.name=evo-loto -c user.email=evo-loto@users.noreply.github.com \
    commit-tree "$tree" "${parents[@]}" -m "Update EVO-Loto state")
  git push origin "$commit:$branch"
  parent=$commit
}
extra=()
if [[ ${DRY_RUN:-false} == true ]]; then extra+=(--dry-run); fi
case "$EVO_ACTION" in
  data) "${cli[@]}" data update || operation_status=$? ;;
  research|resume|evolve)
    group=research; operation=run
    if [[ $EVO_ACTION == evolve ]]; then group=evolve; fi
    if [[ $EVO_ACTION == resume ]]; then operation=resume; fi
    strategy=()
    if [[ $group == research ]]; then strategy=(--strategy "${EVO_STRATEGY:-coverage}"); fi
    remaining=${EVO_BUDGET:-24}
    minutes=${EVO_MINUTES:-5}
    if [[ ! $remaining =~ ^[1-9][0-9]{0,2}$ || ! $minutes =~ ^[1-9][0-9]?$ ]] \
        || ((remaining > 500 || minutes > 20)); then
      echo "Invalid research budget or time limit" >&2
      exit 2
    fi
    deadline=$((SECONDS + 60 * minutes))
    while ((remaining > 0 && SECONDS < deadline)); do
      batch=$((remaining < 24 ? remaining : 24))
      time_left=$(((deadline - SECONDS + 59) / 60))
      result=$("${cli[@]}" "$group" "$operation" --domain "${EVO_DOMAIN:-all}" \
        --budget "$batch" --minutes "$time_left" --allocation "${EVO_ALLOCATION:-fixed}" \
        --workers "${EVO_WORKERS:-1}" --seed "${EVO_SEED:-0}" "${extra[@]}" "${strategy[@]}")
      printf '%s\n' "$result"
      if [[ ${DRY_RUN:-false} == true ]]; then exit 0; fi
      persist_state
      if [[ -n ${EVO_LINE_RESEARCH:-} ]]; then
        (umask 077; printf '%s\n' "$result" >> "$EVO_LINE_RESEARCH")
      fi
      stop=$(python -c 'import json,sys; print(json.load(sys.stdin)["stop"])' <<< "$result")
      if [[ $stop != candidate_budget ]]; then break; fi
      remaining=$((remaining - batch))
    done
    if [[ ${stop:-} == candidate_budget && $remaining -gt 0 && -n ${EVO_LINE_RESEARCH:-} ]]; then
      printf '%s\n' '{"stop":"resource_budget","processed":0}' >> "$EVO_LINE_RESEARCH"
    fi
    exit 0
    ;;
  predict)
    "${cli[@]}" data audit --require-latest \
      --reference "${EVO_DATA_SOURCE:-${EVO_CSV_SOURCE:-lotto-data-hub}}"
    if [[ -z ${EVO_PREDICTION_DEADLINE:-} ]]; then
      EVO_PREDICTION_DEADLINE="$(TZ=Asia/Tokyo date +%F)T${EVO_CUTOFF:?configure EVO_CUTOFF}+09:00"
      export EVO_PREDICTION_DEADLINE
    fi
    forecast=$("${cli[@]}" predict "${extra[@]}")
    printf '%s\n' "$forecast"
    ;;
  nested-merge) python -m src.evo_loto.distributed --db "$EVO_DB" merge "$EVO_PACKETS"/fold-{0,1}.json ;;
  grid-merge) python -m src.evo_loto.distributed_grid --db "$EVO_DB" merge "$EVO_PACKETS"/grid-{0,1}.json ;;
  register-comparison)
    "${cli[@]}" evaluate register-comparison --first-round "${EVO_FIRST_ROUND:?}" \
      --strategy "${EVO_COMPARISON_STRATEGY:?}" --comparator "${EVO_COMPARATOR:?}"
    ;;
  report) ;;
  doctor) "${cli[@]}" system doctor ;;
  *) exit 2 ;;
esac
if [[ ${operation_status:-0} -gt 1 ]]; then exit "$operation_status"; fi
if [[ ${DRY_RUN:-false} == true ]]; then exit 0; fi
persist_state
if [[ $EVO_ACTION == predict && -n ${EVO_LINE_PAYLOAD:-} ]]; then
  (umask 077; printf '%s\n' "$forecast" > "$EVO_LINE_PAYLOAD")
elif [[ $EVO_ACTION == data && ${operation_status:-0} == 0 && -n ${EVO_LINE_RESULT_DB:-} ]]; then
  (umask 077; cp -- "$EVO_DB" "$EVO_LINE_RESULT_DB")
fi
exit "${operation_status:-0}"
