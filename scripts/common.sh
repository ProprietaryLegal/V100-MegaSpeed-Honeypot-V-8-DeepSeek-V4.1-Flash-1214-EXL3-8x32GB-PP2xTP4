# Sourced by every script here: where things are, how a refusal looks. Not run by itself.
set -euo pipefail
unset CDPATH PYTHONPATH  # the caller's own: the first makes cd print, the second puts other packages before ours
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
SETTINGS=$ROOT/config/settings.env

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
say() { echo "== $*"; }

[ -f "$SETTINGS" ] || cp "$ROOT/config/settings.env.example" "$SETTINGS"
while IFS='=' read -r name value || [ -n "$name" ]; do
  name=${name%$'\r'} value=${value%$'\r'}  # an editor on Windows
  case "$name" in
    '' | \#*) continue ;;
    BUILD_DIR | CHECKPOINT_DIR | MODEL_DIR)
      case "$value" in '') die "config/settings.env: $name is empty" ;; /*) ;; '~/'*) value=$HOME/${value:2} ;; *) value=$ROOT/${value#./} ;; esac ;;
    HOST | PORT | SERVED_MODEL_NAME | CARDS | CARD_LIMIT_MIB | JOBS) [ -n "$value" ] || die "config/settings.env: $name is empty" ;;
    *) die "config/settings.env: unknown setting $name" ;;
  esac
  [[ $value != *[\"\'\$]* ]] || die "config/settings.env: write $name without quotes and without \$"
  declare -r "$name=$value"
done < "$SETTINGS"
for name in BUILD_DIR CHECKPOINT_DIR MODEL_DIR HOST PORT SERVED_MODEL_NAME CARDS CARD_LIMIT_MIB JOBS; do
  [ -n "${!name:-}" ] || die "config/settings.env: $name is missing; see config/settings.env.example"
done
for name in ROOT BUILD_DIR CHECKPOINT_DIR MODEL_DIR; do
  [[ ${!name} != *[[:space:]]* ]] || die "there is a space in the folder name \"${!name}\", and the compiler's build files break at it. Clone into another folder, or name another one in config/settings.env"
done
MODEL_GB=352  # what MODEL_DIR holds in the end
VENV=$BUILD_DIR/venv PY=$BUILD_DIR/venv/bin/python
CUDA_128=$BUILD_DIR/cuda-12.8 CUDA_126=$BUILD_DIR/cuda-12.6 CUDA_124=$BUILD_DIR/cuda-12.4 SITE=$BUILD_DIR/venv/lib/python3.12/site-packages

need_commands() {
  local c missing=()
  for c in "$@"; do
    command -v "$c" > /dev/null || { case $c in nvidia-*) die "$c is missing: the NVIDIA driver is not installed (550 to 580, see RUNNING.md)" ;; esac; missing+=("$c"); }
  done
  [ "${#missing[@]}" = 0 ] || die "missing on this machine: ${missing[*]}. On Ubuntu 24.04: sudo apt-get install -y \$(cat config/apt-packages.txt)"
}
server() {  # the process number of the server that start.sh started, if it is still that server
  local pid; pid=$(cat "$BUILD_DIR/run/server.pid" 2> /dev/null) && [[ $(tr '\0' ' ' 2> /dev/null < "/proc/$pid/cmdline") == *"$BUILD_DIR/run/serve.yaml"* ]] && echo "$pid"
}
model_is() { cat "$ROOT/config/converted.sha256" "$ROOT/config/experts.sha256" "$ROOT/config/official-experts.json" | sha256sum | cut -d' ' -f1; }  # which model this version serves
model_done() { [ "$(cat "$MODEL_DIR/complete" 2> /dev/null)" = "$(model_is)" ]; }
ssd_layout() { [ -e "$MODEL_DIR/.ssd-layout" ] || [ -d "$MODEL_DIR/packed576" ]; }
check_layout() { python3.12 -I "$ROOT/scripts/ssd_layout.py" --check "$MODEL_DIR"; }
engram_permissions() {  # check.sh also runs before the download. Never chmod the user's file.
  local file=$MODEL_DIR/engram.bin mode
  [ -e "$file" ] && grep -qx 'VLLM_V41_ENGRAM_SSD=1' "$ROOT/config/engine.env" || return 0
  # Same test as the reader: the mode of the target, not whether this user can write it.
  [ -f "$file" ] && mode=$(stat -Lc %a "$file") && (( (8#$mode & 0222) == 0 )) && return 0
  echo "VLLM_V41_ENGRAM_SSD=1 needs a read-only regular file: $file. Stop the server and finish the download or conversion before chmod a-w, or remove the switch from config/engine.env"
  return 1
}
official() {  # the experts in the model's own format, the last part of the model; needs MODEL_DIR/.lock
  say "the experts in the model's own format"
  python3.12 -I "$ROOT/convert/official.py" "$ROOT/config/official-experts.json" "$MODEL_DIR" || die "not every expert is there yet, see above; start again"
  model_is > "$MODEL_DIR/complete"
}
holds() { local gb; gb=$(du -DsB1000000000 "$1" 2> /dev/null | cut -f1 || true); echo "${gb:-0}"; }  # GB in a folder; du fails at a drive's lost+found and still says it
need_space() {  # need_space FOLDER GB WHAT
  mkdir -p "$1"
  local free; free=$(df -B1000000000 --output=avail "$1" | tail -1 | tr -d ' ')
  [ "$free" -ge "$2" ] || die "$3 needs $2 GB free in $1, there are $free GB. Free some, or name another folder in config/settings.env"
}

fetch() {  # one line of a download list: repository, revision, path there, name here, bytes, sha256
  local file=$DIR/$4 there=$DIR/$4  # a downloaded file gets its name only when its checksum was right
  [ "$(cat "$file.ok" 2> /dev/null)" = "$6" ] && [ "$(stat -Lc %s "$file" 2> /dev/null)" = "$5" ] && return
  mkdir -p "$(dirname "$file")"
  if ! [ -f "$file" ]; then
    echo "download $4, $(($5 / 1000000)) MB"
    if ! [ -f "$file.part" ] || [ "$(stat -c %s "$file.part")" -lt "$5" ]; then
      curl -fsSL --connect-timeout 60 --speed-limit 1000 --speed-time 120 -C - -o "$file.part" "https://huggingface.co/$1/resolve/$2/$3" || { echo "$4: the download stopped; start again to go on" >&2; return 1; }
    fi
    there=$file.part
  fi
  if [ "$(sha256sum < "$there" | cut -d' ' -f1)" != "$6" ]; then
    if [ "$there" = "$file" ] && [ "$(realpath "$file")" != "$(realpath "$DIR")/$4" ]; then  # another build may be running from it
      echo "$4 is not the published file; a link leads to $(realpath "$file"), so it stays as it is. Take the link away, or name another folder in config/settings.env" >&2; return 1
    fi
    mv "$there" "$file.bad"; echo "$4 is not the published file; it is now $file.bad. Delete it and start again" >&2; return 1
  fi
  [ "$there" = "$file" ] || mv "$there" "$file"
  echo "$6" > "$file.ok"; echo "checked  $4"
}
lacking() {  # what MODEL_DIR does not hold in its full size: the first such file, nothing when all are there. The second list is of the experts in the model's own format
  local name bytes
  while read -r _ _ _ name bytes _; do
    [ "$(stat -Lc %s "$MODEL_DIR/$name" 2> /dev/null)" = "$bytes" ] || { echo "$name"; return; }
  done < <(grep -v '^#' "$ROOT/config/model.txt")
  [ "$(python3.12 -I "$ROOT/convert/official.py" --bytes "$ROOT/config/official-experts.json" "$MODEL_DIR")" = 0 ] || echo "a file in official/"
}
fetch_list() {  # fetch_list LIST FOLDER WHAT [BYTES]: every file of the list into the folder, four at once; goes on where it was. BYTES: what the caller fetches there afterwards
  local list left; list=$(grep -v '^#' "$1"); mkdir -p "$2"
  exec 9> "$2/.lock"; flock -n 9 || { [ $? = 1 ] && die "another download or a conversion is at work in $2"; die "files cannot be locked in $2; name a folder on a drive of this machine in config/settings.env"; }
  left=$(while read -r _ _ _ name bytes _; do f=$2/$name; [ -f "$f" ] || echo $((bytes - $(stat -Lc %s "$f.part" 2> /dev/null || echo 0))); done <<< "$list" | awk -v s="${4:-0}" '{s += $1} END {print int(s / 1e9) + 1}')
  need_space "$2" "$left" "the rest of $3"
  export -f fetch; export DIR=$2
  xargs -P 4 -L 1 bash -c 'fetch "$@" || exit 1' fetch <<< "$list" || die "not every file is there yet, see above"
}
