# ANSI banner for start.sh (sourced by start.sh).
banner() {
  local c1=$'\033[1;35m' c2=$'\033[1;36m' r=$'\033[0m'
  [[ -t 1 ]] || { c1=; c2=; r=; }
  printf '%s' "$c1"
  cat <<'EOF'
   ____ ___  _   _ _____ ____  _____
  / ___/ _ \| | | | ____|  _ \| ____|
 | |  | | | | |_| |  _| | |_) |  _|
 | |__| |_| |  _  | |___|  _ <| |___
  \____\___/|_| |_|_____|_| \_\_____|
EOF
  printf '%s  T R A N S C R I B E   2%s\n' "$c2" "$r"
}
