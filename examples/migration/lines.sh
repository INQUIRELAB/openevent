for f in "$@"; do printf "%s %s\n" "$(grep -cv "^[[:space:]]*$" "$f")" "$f"; done
