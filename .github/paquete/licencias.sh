#!/bin/bash
# Escribe las licencias de lo que lleva dentro el programa: la lista de bibliotecas y, debajo,
# los textos. Las que dan a elegir se usan con la Apache-2.0, que está una sola vez.
set -euo pipefail
shopt -s nullglob nocaseglob extglob

list="$(cargo tree --locked -p kartlab -e normal,no-proc-macro --prefix none \
  --format '{p}|{l}' --no-dedupe | sort -u)"
registry=("${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/)

names=()
texts=()             # los textos distintos, en el orden en que salen
declare -A users=()  # y las bibliotecas de cada uno
while IFS='|' read -r package license; do
  [[ $package == *'('* ]] && continue # es de este repositorio
  library="${package/ v/ }"
  names+=("$library: $license")
  folder="${registry[0]}${library/ /-}"
  case "$license" in
    *AND*) files=("$folder"/@(licen[cs]e|copying|notice)*) ;;
    *Apache-2.0*) files=("$folder"/notice*) ;;
    *) files=("$folder"/@(licen[cs]e|copying|unlicense|notice)*)
      if [ ${#files[@]} -eq 0 ]; then
        echo "No se encuentra la licencia de $library en $folder" >&2
        exit 1
      fi ;;
  esac
  for file in "${files[@]}"; do
    IFS= read -r -d '' text < "$file" || true
    [[ -v users["$text"] ]] || texts+=("$text")
    users["$text"]+="${users["$text"]:+, }$library"
  done
done <<< "$list"

cat <<'EOT'
Licencias de lo que lleva dentro KART LAB
=========================================

El juego tiene licencia MIT, que está en LICENSE. La paleta de colores es Resurrect 64, de
Kerrie Lake. El programa lleva dentro la biblioteca estándar de Rust y las bibliotecas de esta
lista. Las que dan a elegir se usan con la Apache-2.0.

EOT
printf '%s\n' "${names[@]}"
line="$(printf '%.0s-' {1..60})"
for text in "${texts[@]}"; do
  printf '\n\n%s\n%s\n\n%s\n' "${users["$text"]}" "$line" "$text"
done | tr -d '\r'
printf '\n\nApache-2.0\n%s\n\n' "$line"
cat "$(rustc --print sysroot | tr '\\' '/')/share/doc/rust/licenses/Apache-2.0.txt"
